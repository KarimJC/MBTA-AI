"""Optimize one subway line over an existing tract map."""

import math
import random
from typing import TypeAlias

from state import State
from subwayMap import Map
from subwayProblems import MAX_TURN_DEGREES, MIN_RADIUS_KM, SubwayLineProblem

Line: TypeAlias = tuple[State, ...]
AnnealingResult: TypeAlias = tuple[Line, float]

# Starting temperature as a share of totalWalkingHours (person-hours/day if
# everyone walks). Lines are scored in person-hours saved, so a move that
# loses this much is accepted with probability 1/e at the start. The
# temperature cools to 1% of its start by the last iteration.
INITIAL_TEMPERATURE_SHARE = 0.01

def propose_line(
    line: Line,
    neighbors: dict[State, tuple[State, ...]],
    max_stations: int,
    fixed_start: bool,
    rng: random.Random,
) -> Line:
    """Sample a local edit to the current station sequence."""
    move = rng.choice(("insert", "remove", "replace", "reverse"))
    first_editable = int(fixed_start)
    if move == "insert":
        if len(line) == max_stations:
            return line
        index = rng.randrange(first_editable, len(line) + 1)
        right = index
    else:
        if len(line) == first_editable:
            return line
        index = rng.randrange(first_editable, len(line))
        right = index + 1

    if move == "reverse":
        end = rng.randrange(right, len(line) + 1)
        return line[:index] + line[index:end][::-1] + line[end:]
    if move == "remove":
        return line[:index] + line[right:]

    before = line[index - 1] if index > 0 else None
    after = line[right] if right < len(line) else None
    anchor = before if before is not None else after
    if anchor is None:
        return line
    adjacent = neighbors[anchor]
    candidates = [
        station for station in adjacent
        if station not in line and (after is None or before is None
                                    or station in neighbors[after])
    ]
    if not candidates:
        return line
    return line[:index] + (rng.choice(candidates),) + line[right:]


def anneal_line(
    subway_map: Map,
    max_stations: int,
    *,
    start: State | None = None,
    seed: int = 0,
    iterations: int = 5000,
    restarts: int = 8,
    min_radius_km: float = MIN_RADIUS_KM,
    max_turn_degrees: float = MAX_TURN_DEGREES,
    initial_temperature_share: float = INITIAL_TEMPERATURE_SHARE,
) -> AnnealingResult:
    """
    Return the best feasible line found and its score, person-hours/day saved
    (subway_map.evaluateLine, the same score greedy and A* use). Raises
    ValueError if no line can be seeded.
    """
    if max_stations < 2 or iterations < 1 or restarts < 1:
        raise ValueError("Use at least two stations, one iteration, and one restart")

    rng = random.Random(seed)
    # The problem holds the line rules (spacing, turn) shared with greedy and A*;
    # lines are scored by the map, also shared.
    rules = SubwayLineProblem(subway_map, start if start is not None else subway_map.states[0],
                              maxStations=max_stations, maxRadius=subway_map.radius,
                              minRadius=min_radius_km, maxTurnDegrees=max_turn_degrees)
    neighbors: dict[State, tuple[State, ...]] = {
        station: tuple(
            neighbor for neighbor in rules.stationsInRange(station)
            if rules.canExtend((station,), neighbor)
        )
        for station in subway_map.states
    }
    starts = subway_map.states if start is None else (start,)
    starts = [station for station in starts if neighbors[station]]
    if not starts:
        raise ValueError("No feasible two-station line under the given constraints")

    initial_temperature = max(1e-9, initial_temperature_share
                              * subway_map.travelModel.totalWalkingHours)
    cooling = 0.01 ** (1 / max(1, iterations - 1))
    best_line: Line = ()
    best_score: float = -math.inf

    for _ in range(restarts):
        first = rng.choice(starts)
        line: Line = (first, rng.choice(neighbors[first]))
        score = subway_map.evaluateLine(line)
        if score > best_score:
            best_line, best_score = line, score

        temperature = initial_temperature
        for _ in range(iterations):
            candidate: Line = propose_line(line, neighbors, max_stations, start is not None, rng)
            if candidate != line and len(candidate) >= 2 and rules.isValidLine(candidate):
                candidate_score = subway_map.evaluateLine(candidate)
                change = candidate_score - score
                if change >= 0 or rng.random() < math.exp(change / temperature):
                    line, score = candidate, candidate_score
                    if score > best_score:
                        best_line, best_score = line, score
            temperature *= cooling

    return best_line, best_score
