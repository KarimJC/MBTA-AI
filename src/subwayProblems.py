from itertools import combinations

import search
import util


# Default line rules. Override per problem through the constructor.
MIN_RADIUS_KM = 0.8
MAX_RADIUS_KM = 5.0
MAX_TURN_DEGREES = 30.0
# Weight on time saved against km of track in the step cost.
ALPHA = 1.0


class SubwayLineProblem(search.SearchProblem):
    """
    Build a line one station at a time, starting from `start`. Each new station
    must be between `minRadius` and `maxRadius` km from the current last
    station, must not turn the line by more than `maxTurnDegrees`, and must
    not already be on the line.
    """

    def __init__(self, subwayMap, start, maxStations, maxRadius=MAX_RADIUS_KM,
                 minRadius=MIN_RADIUS_KM, maxTurnDegrees=MAX_TURN_DEGREES, alpha=ALPHA):
        """
          subwayMap: a Map (subwayMap.py)
          start: the State the line starts from
          maxRadius: max km between consecutive stations. Candidates come
                     from subwayMap.getNearbyTracts, so a maxRadius larger than
                     the Map's own radius has no extra effect.
          maxStations: the line is finished once it has this many stations
          minRadius: min km between consecutive stations
          maxTurnDegrees: max change of heading at any station, in degrees
          alpha: weight on time saved in getStepCost. Small alpha favors
                 short, cheap lines; large alpha favors saving the most time.
        """
        if minRadius > maxRadius:
            raise ValueError("minRadius must not exceed maxRadius")
        self.subwayMap = subwayMap
        self.startState = (start,)
        self.maxRadius = maxRadius
        self.maxStations = maxStations
        self.minRadius = minRadius
        self.maxTurnDegrees = maxTurnDegrees
        self.alpha = alpha

        # Bookkeeping, for comparing algorithms
        self.expanded = 0

    def getStartState(self):
        return self.startState

    def isGoalState(self, state):
        """
        True once the line has maxStations stations.

        A line that dead-ends earlier (no valid next station) is not a goal:
        getSuccessors returns nothing for it, so the search drops it and
        tries other lines. Counting dead ends as goals would let A* prefer
        short lines, since every step adds a positive cost.
        """
        return len(state) >= self.maxStations

    # Line rules. getSuccessors and annealing.py both use these, so every
    # algorithm builds lines under the same constraints.

    def isSpacingAllowed(self, station, other):
        """
        True if `other` is between minRadius and maxRadius km from `station`.
        """
        return self.minRadius <= util.distance(station, other) <= self.maxRadius

    def stationsInRange(self, station):
        """
        Returns the tracts between minRadius and maxRadius km from `station`.
        """
        return [s for s in self.subwayMap.getNearbyTracts(station)
                if self.isSpacingAllowed(station, s)]

    def isTurnAllowed(self, previous, station, following):
        """
        True if the line may go previous -> station -> following without
        turning more than maxTurnDegrees at `station`.
        """
        return util.turn_degrees(previous, station, following) <= self.maxTurnDegrees + 1e-9

    def canExtend(self, line, station):
        """
        True if `station` may be added to the end of `line` (a tuple of States).
        """
        last = line[-1]
        if station in line:
            return False
        if not self.isSpacingAllowed(last, station):
            return False
        if len(line) >= 2 and not self.isTurnAllowed(line[-2], last, station):
            return False
        return True

    def isValidLine(self, line):
        """
        True if every station of `line` could have been added in order under
        the rules above. Does not check maxStations.
        """
        if not line:
            return False
        return all(self.canExtend(line[:i], line[i]) for i in range(1, len(line)))

    def nextStations(self, state):
        """
        Returns the tracts that may be added to the end of the line `state`.
        """
        if len(state) >= self.maxStations:
            return []
        return [s for s in self.subwayMap.getNearbyTracts(state[-1]) if self.canExtend(state, s)]

    def getSuccessors(self, state):
        """
        Returns a list of (nextState, action, stepCost) where action is the
        tract added, nextState is state + (action,), and stepCost is
        getStepCost(state, action).
        """
        self.expanded += 1
        return [(state + (station,), station, self.getStepCost(state, station))
                for station in self.nextStations(state)]

    def getStepCost(self, state, nextStation):
        """
        The non-negative cost of adding `nextStation` to the line `state`:

          alpha * (1 - hoursSaved / totalWalkingHours) + segmentKm

        hoursSaved is the extra person-hours/day the station saves, and
        totalWalkingHours is the person-hours/day if everyone walked (no line
        can save more). The first term is the share of walking time this
        step leaves unsaved, between 0 and 1; segmentKm is the track it adds.
        Every line has the same number of steps, so the "1 -" shifts all
        lines equally and does not change which one is best.
        """
        model = self.subwayMap.travelModel
        unsavedShare = 1 - model.shareOfWalking(model.marginalSaving(state, nextStation))
        return self.alpha * max(0.0, unsavedShare) + util.distance(state[-1], nextStation)

    def getCostOfActions(self, actions):
        """
        Returns the total cost of adding `actions` (a list of States) to the
        start state in order. If any step is illegal, return 999999.
        """
        line = self.startState
        total = 0.0
        for station in actions:
            if len(line) >= self.maxStations or not self.canExtend(line, station):
                return 999999
            total += self.getStepCost(line, station)
            line = line + (station,)
        return total

    def evaluateLine(self, state):
        """
        Objective for a finished line: total trips/day between every pair of
        its stations (both directions).
        """
        return sum(self.subwayMap.getTotalTrips(a.id, b.id)
                   for a, b in combinations(state, 2))


def greedyHeuristic(state, problem):
    """
    For greedy search (greedy.py). Returns the person-hours/day of walking the line
    `state` leaves unsaved:

      totalWalkingHours - hoursSaved(state)

    Lower means the line already saves more, so greedy always extends the
    line that saves the most time. Never negative, since no line saves more
    than totalWalkingHours.
    """
    return problem.subwayMap.travelModel.unsavedHours(state)


def aStarHeuristic(state, problem):
    """
    For A* search (astar.py). A lower bound on the cost of the remaining steps, so A*
    still returns the cheapest line. With remainingSteps stations still to add:

      alpha * (remainingSteps - unsavedShare) + remainingSteps * minRadius

    unsavedShare = (totalWalkingHours - hoursSaved(state)) / totalWalkingHours
    is the most the remaining steps could still save, as a share of all
    walking time. Each remaining step costs alpha * (1 - its share saved), so
    together they cost at least alpha * (remainingSteps - unsavedShare). Each
    also adds at least minRadius km of track. Never negative: unsavedShare is
    at most 1, and the result is 0 once the line is complete.
    """
    remainingSteps = max(0, problem.maxStations - len(state))
    if remainingSteps == 0:
        return 0.0
    model = problem.subwayMap.travelModel
    unsavedShare = model.shareOfWalking(model.unsavedHours(state))
    estimate = (problem.alpha * (remainingSteps - unsavedShare)
                + remainingSteps * problem.minRadius)
    return max(0.0, estimate)


def bestStartLine(subwayMap, searchFunction, maxStations, heuristic=None, alpha=ALPHA, **rules):
    """
    Run `searchFunction` from every tract and return (problem, actions) for the
    start whose finished line saves the most time (subwayMap.evaluateLine).
    Starts where the search finds no line of maxStations stations are skipped.
    Returns (None, None) if no start works.

      heuristic: passed to searchFunction when given (greedy, A*)
      alpha: step-cost weight, see SubwayLineProblem
      rules: maxRadius, minRadius, maxTurnDegrees overrides
    """
    bestProblem, bestActions, bestScore = None, None, float("-inf")
    for start in subwayMap.states:
        problem = SubwayLineProblem(subwayMap, start, maxStations, alpha=alpha, **rules)
        if heuristic is None:
            actions = searchFunction(problem)
        else:
            actions = searchFunction(problem, heuristic)
        if actions is None or len(actions) + 1 < maxStations:
            continue
        score = subwayMap.evaluateLine(problem.getStartState() + tuple(actions))
        if score > bestScore:
            bestProblem, bestActions, bestScore = problem, list(actions), score
    return bestProblem, bestActions
