"""Build one subway line with greedy best-first search over a tract map."""

from functools import partial
from typing import TypeAlias

import util
from state import State
from subwayMap import Map
from subwayProblems import (MAX_TURN_DEGREES, MIN_RADIUS_KM, SubwayLineProblem,
                            bestStartLine, greedyHeuristic)

Line: TypeAlias = tuple[State, ...]
GreedyResult: TypeAlias = tuple[Line, float]

# Most lines a single search may expand before giving up on its start.
MAX_EXPANSIONS = 2000


def greedy_search(problem: SubwayLineProblem, heuristic=greedyHeuristic,
                  max_expansions: int = MAX_EXPANSIONS) -> list[State] | None:
    """
    Always expand the partial line with the lowest heuristic (by default the
    line that leaves the least walking time unsaved), ignoring cost so far.
    If that line dead-ends, the next best one is tried.

    Returns the stations added after the start, or None if no full line is
    found within max_expansions.
    """
    # Frontier entries are (line, stations added). Each line is reached by
    # exactly one path, so no explored set is needed.
    frontier = util.PriorityQueue()
    start = problem.getStartState()
    frontier.push((start, []), heuristic(start, problem))

    expansions = 0
    while not frontier.isEmpty() and expansions < max_expansions:
        line, actions = frontier.pop()
        if problem.isGoalState(line):
            return actions

        # Extend the line by every station the line rules allow.
        expansions += 1
        for next_line, station, _ in problem.getSuccessors(line):
            frontier.push((next_line, actions + [station]), heuristic(next_line, problem))

    return None


def greedy_line(
    subway_map: Map,
    max_stations: int,
    *,
    start: State | None = None,
    min_radius_km: float = MIN_RADIUS_KM,
    max_turn_degrees: float = MAX_TURN_DEGREES,
    max_expansions: int = MAX_EXPANSIONS,
) -> GreedyResult:
    """
    Return the best line greedy finds and its score (person-hours/day saved).
    Searches from `start` if given, otherwise from every tract, keeping the
    line that saves the most time. Raises ValueError if no full line exists.
    """
    if max_stations < 2:
        raise ValueError("Use at least two stations")

    # Same line rules as annealing and A*; maxRadius is the map's radius.
    rules = dict(maxRadius=subway_map.radius, minRadius=min_radius_km,
                 maxTurnDegrees=max_turn_degrees)
    search = partial(greedy_search, max_expansions=max_expansions)

    # Fixed start: one search. Otherwise try every start and keep the best.
    if start is not None:
        problem = SubwayLineProblem(subway_map, start, max_stations, **rules)
        actions = search(problem, greedyHeuristic)
    else:
        problem, actions = bestStartLine(subway_map, search, max_stations,
                                         heuristic=greedyHeuristic, **rules)

    if problem is None or actions is None:
        raise ValueError(f"No {max_stations}-station line fits the spacing and turn limits")

    line = problem.getStartState() + tuple(actions)
    return line, subway_map.evaluateLine(line)
