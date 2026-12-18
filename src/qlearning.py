"""Build one subway line with approximate Q-learning over a tract map.

The line is built as an episode: the state is the partial line, an action is
a station the line rules allow next (SubwayLineProblem.nextStations), and the
reward is the extra time that station saves (TravelTimeModel.marginalSaving),
as a percent of all walking time. Rewards add up to the line's timeSaved, so
the agent maximizes the same objective as greedy, A* and annealing.

Q(line, station) is a weighted sum of features (LineFeatures), and the
weights are learned with the Q-learning update. Once trained, the policy
picks the station with the highest Q at every step.
"""

import math
import random
from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np

import util
from state import State
from subwayMap import Map
from subwayProblems import MAX_TURN_DEGREES, MIN_RADIUS_KM, SubwayLineProblem

Line: TypeAlias = tuple[State, ...]

# Training defaults. Override through rl_line / train.
EPISODES = 3000
LEARNING_RATE = 0.01
EPSILON_START = 1.0
EPSILON_END = 0.05
# Epsilon falls linearly from EPSILON_START to EPSILON_END over this share of
# the episodes, then stays at EPSILON_END.
EXPLORE_SHARE = 0.8
# The learning rate falls linearly to this share of its start by the last episode.
FINAL_LEARNING_RATE_SHARE = 0.1
# Largest TD error used in one update, so one surprising reward cannot blow
# up the weights.
TD_CLIP = 5.0
# Rewards are percent of totalWalkingHours, so a line's return is the
# percent of all walking time it saves.
REWARD_SCALE = 100.0
# A tract counts as served by a station within this many km (a short walk).
CATCHMENT_KM = 1.0

FEATURE_NAMES = (
    "bias",
    "linked demand",       # demand between newly served tracts and the line's tracts
    "unserved demand",     # demand from newly served tracts to tracts no station serves yet
    "unserved x steps",    # the same, scaled by the share of stations still to add
    "segment length",      # km to the new station / maxRadius
    "turn",                # turn at the current last station / maxTurnDegrees
    "next options",        # legal next stations after this one / most any tract has
    "steps remaining",     # share of stations still to add after this one
    "centrality",          # 1 at the map's center, 0 at its farthest tract
)


class LineFeatures:
    """
    Computes the feature vector f(line, station) for adding `station` to the
    end of `line`. Everything that does not depend on the line is computed
    once here, so a feature vector costs a few array lookups.

    Demand is weighted by distance (trips * km, both directions), because the
    time a line can save on a trip grows with how far the commuter would walk.
    """

    def __init__(self, problem: SubwayLineProblem, catchmentKm: float = CATCHMENT_KM):
        self.problem = problem
        model = problem.subwayMap.travelModel
        coords = model.coords
        n = len(coords)
        dist = np.hypot(*(coords[:, None, :] - coords[None, :, :]).transpose(2, 0, 1))

        demand = np.zeros((n, n))
        np.add.at(demand, (model.origins, model.dests), model.trips)
        # weightedDemand[i, j]: person-km/day walked between tracts i and j.
        self.weightedDemand = (demand + demand.T) * dist
        self.catchment = dist <= catchmentKm

        # Most weighted demand any single station's catchment touches, so the
        # demand features stay near [0, 1].
        perTract = self.weightedDemand.sum(axis=1)
        self.demandScale = max(float((self.catchment * perTract[None, :]).sum(axis=1).max()), 1e-12)

        center = coords.mean(axis=0)
        fromCenter = np.hypot(*(coords - center).T)
        self.centrality = 1 - fromCenter / max(float(fromCenter.max()), 1e-12)

        self.maxOptions = max(1, max(len(problem.stationsInRange(s))
                                     for s in problem.subwayMap.states))

    def lineContext(self, line: Line):
        """
        The parts of the features that depend only on `line`, shared by all of
        its candidate stations: which tracts it serves, and each tract's
        weighted demand to served and to unserved tracts.
        """
        served = self.catchment[[s.id for s in line]].any(axis=0)
        toServed = self.weightedDemand @ served
        toUnserved = self.weightedDemand @ ~served
        return served, toServed, toUnserved

    def features(self, line: Line, station: State, context) -> np.ndarray:
        problem = self.problem
        served, toServed, toUnserved = context
        newlyServed = self.catchment[station.id] & ~served
        stepsLeft = problem.maxStations - len(line) - 1
        stepsShare = stepsLeft / max(1, problem.maxStations - 1)
        unserved = toUnserved[newlyServed].sum() / self.demandScale
        turn = (util.turn_degrees(line[-2], line[-1], station) / max(problem.maxTurnDegrees, 1e-9)
                if len(line) >= 2 else 0.0)
        options = len(problem.nextStations(line + (station,))) / self.maxOptions
        return np.array([
            1.0,
            toServed[newlyServed].sum() / self.demandScale,
            unserved,
            unserved * stepsShare,
            util.distance(line[-1], station) / problem.maxRadius,
            turn,
            options,
            stepsShare,
            self.centrality[station.id],
        ])

    def candidates(self, line: Line):
        """
        Returns (stations, featureMatrix) for every legal next station of
        `line`, one row per station. Both are empty when the line is finished
        or dead-ends.
        """
        stations = self.problem.nextStations(line)
        if not stations:
            return [], np.empty((0, len(FEATURE_NAMES)))
        context = self.lineContext(line)
        return stations, np.array([self.features(line, s, context) for s in stations])


@dataclass
class TrainingResult:
    weights: np.ndarray
    # Return (percent of walking time saved) of every training episode, in order.
    returns: list[float] = field(default_factory=list)


def reward(problem: SubwayLineProblem, line: Line, station: State) -> float:
    """Percent of all walking time that adding `station` to `line` saves."""
    model = problem.subwayMap.travelModel
    return REWARD_SCALE * model.shareOfWalking(model.marginalSaving(line, station))


def train(problem: SubwayLineProblem, starts: list[State], *, episodes: int = EPISODES,
          learning_rate: float = LEARNING_RATE, seed: int = 0,
          features: LineFeatures | None = None) -> TrainingResult:
    """
    Learn the weights of Q(line, station) = weights . f(line, station) with
    epsilon-greedy Q-learning (no discounting). Each episode starts from a
    random station of `starts` and ends when the line is full or dead-ends.
    `problem` supplies the line rules; its own start state is not used.
    """
    if episodes < 1:
        raise ValueError("Use at least one episode")
    if not starts:
        raise ValueError("No start station has a legal next station")
    features = features or LineFeatures(problem)
    rng = random.Random(seed)
    weights = np.zeros(len(FEATURE_NAMES))
    result = TrainingResult(weights)
    exploreEpisodes = max(1, int(EXPLORE_SHARE * episodes))

    for episode in range(episodes):
        progress = min(1.0, episode / exploreEpisodes)
        epsilon = EPSILON_START + (EPSILON_END - EPSILON_START) * progress
        rate = learning_rate * (1 - (1 - FINAL_LEARNING_RATE_SHARE) * episode / episodes)

        line: Line = (rng.choice(starts),)
        stations, matrix = features.candidates(line)
        total = 0.0
        while stations:
            if rng.random() < epsilon:
                choice = rng.randrange(len(stations))
            else:
                choice = int(np.argmax(matrix @ weights))
            station, phi = stations[choice], matrix[choice]
            r = reward(problem, line, station)
            total += r

            nextLine = line + (station,)
            nextStations, nextMatrix = features.candidates(nextLine)
            # A full or dead-ended line has no future reward.
            future = float(np.max(nextMatrix @ weights)) if nextStations else 0.0
            error = r + future - float(phi @ weights)
            weights += rate * max(-TD_CLIP, min(TD_CLIP, error)) * phi

            line, stations, matrix = nextLine, nextStations, nextMatrix
        result.returns.append(total)

    return result


def rollout(features: LineFeatures, weights: np.ndarray, start: State) -> Line:
    """Build a line from `start`, always adding the station with the highest Q."""
    line: Line = (start,)
    stations, matrix = features.candidates(line)
    while stations:
        line = line + (stations[int(np.argmax(matrix @ weights))],)
        stations, matrix = features.candidates(line)
    return line


def rl_line(
    subway_map: Map,
    max_stations: int,
    *,
    start: State | None = None,
    seed: int = 0,
    episodes: int = EPISODES,
    learning_rate: float = LEARNING_RATE,
    min_radius_km: float = MIN_RADIUS_KM,
    max_turn_degrees: float = MAX_TURN_DEGREES,
) -> tuple[Line, float, TrainingResult]:
    """
    Train a policy, then return the line it builds, its score (person-hours/day
    saved, subway_map.evaluateLine) and the training result. With `start`,
    training and the final line both start there. Otherwise each training
    episode starts at a random tract, and the policy builds a line from every
    tract; the one that saves the most time is returned.

    The policy cannot back up, so a line may dead-end before max_stations;
    such a line simply saves less. Raises ValueError if no start has a legal
    next station.
    """
    if max_stations < 2:
        raise ValueError("Use at least two stations")
    # Same line rules as the other searches; maxRadius is the map's radius.
    problem = SubwayLineProblem(subway_map, start or subway_map.states[0], max_stations,
                                maxRadius=subway_map.radius, minRadius=min_radius_km,
                                maxTurnDegrees=max_turn_degrees)
    candidates = [start] if start is not None else subway_map.states
    starts = [s for s in candidates if problem.nextStations((s,))]
    if not starts:
        raise ValueError("No feasible two-station line under the given constraints")

    features = LineFeatures(problem)
    training = train(problem, starts, episodes=episodes, learning_rate=learning_rate,
                     seed=seed, features=features)
    best_line, best_score = (), -math.inf
    for s in starts:
        line = rollout(features, training.weights, s)
        score = subway_map.evaluateLine(line)
        if score > best_score:
            best_line, best_score = line, score
    return best_line, best_score, training
