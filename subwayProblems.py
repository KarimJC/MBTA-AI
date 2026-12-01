from itertools import combinations

import search
import util


class SubwayLineProblem(search.SearchProblem):
    """
    Build a line one station at a time, starting from `start`. Each new station
    must be within `radius` km of the current last station and not already on
    the line.
    """

    def __init__(self, subwayMap, start, radius, maxStations, maxLengthKm=None):
        """
          subwayMap: a Map (subwayMap.py)
          start: the State the line starts from
          radius: max km between consecutive stations
          maxStations: the line is finished once it has this many stations
          maxLengthKm: optional total track budget, in km
        """
        self.subwayMap = subwayMap
        self.startState = (start,)
        self.radius = radius
        self.maxStations = maxStations
        self.maxLengthKm = maxLengthKm

        # Bookkeeping, for comparing algorithms
        self._expanded = 0

    def getStartState(self):
        return self.startState

    def isGoalState(self, state):
        """
        True once the line has maxStations stations, would go over
        maxLengthKm, or has no valid next station.
        """
        util.raiseNotDefined()

    def getSuccessors(self, state):
        """
        Returns a list of (nextState, action, stepCost) where action is the
        tract added, nextState is state + (action,), and stepCost is
        getStepCost(state, action). Candidates come from
        subwayMap.getSuccessors(state[-1], radius), minus tracts already on
        the line.
        """
        util.raiseNotDefined()

    def getStepCost(self, state, nextStation):
        """
        The non-negative cost of adding `nextStation` to the line `state`.
        Must be >= 0 for uniformCostSearch / aStarSearch to be correct.
        """
        util.raiseNotDefined()

    def getCostOfActions(self, actions):
        """
        Returns the total cost of adding `actions` (a list of States) to the
        start state in order. If any step is illegal, return 999999.
        """
        util.raiseNotDefined()

    def evaluateLine(self, state):
        """
        Objective for a finished line: total trips/day between every pair of
        its stations (both directions).
        """
        return sum(self.subwayMap.getTotalTrips(a.id, b.id)
                   for a, b in combinations(state, 2))


def tripsHeuristic(state, problem):
    """
    Estimate of the remaining cost from `state`, based on trips/day between
    nearby tracts and the stations already on the line.
    """
    util.raiseNotDefined()


def tripsPerKmHeuristic(state, problem):
    """
    Like tripsHeuristic, but weighted by the extra track length needed.
    """
    util.raiseNotDefined()


def bestStartLine(subwayMap, searchFunction, radius, maxStations, maxLengthKm=None):
    """
    Run `searchFunction` from every tract and return (problem, actions) for the
    start whose line has the highest evaluateLine score.
    """
    util.raiseNotDefined()
