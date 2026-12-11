"""Build one subway line with A* search over a tract map."""

from functools import partial
from typing import TypeAlias

import util
from state import State
from subwayMap import Map
from subwayProblems import (ALPHA, MAX_TURN_DEGREES, MIN_RADIUS_KM, SubwayLineProblem,
                            aStarHeuristic, bestStartLine)

Line: TypeAlias = tuple[State, ...]
AStarResult: TypeAlias = tuple[Line, float]

# Most lines a single search may expand before giving up on its start.
MAX_EXPANSIONS = 20000


def astar_search(problem: SubwayLineProblem, heuristic=aStarHeuristic,
                 max_expansions: int = MAX_EXPANSIONS) -> list[State] | None:
    """
    Always expand the partial line with the lowest g + h, where g is the
    cost of the line so far (getStepCost summed) and h is the heuristic
    (by default aStarHeuristic, which is admissible and consistent). The
    first full line popped is then the cheapest one from this start.

    Returns the stations added after the start, or None if no full line is
    found within max_expansions.
    """
    # Frontier entries are (line, stations added, cost so far). Each line is
    # reached by exactly one path, so no explored set is needed.
    frontier = util.PriorityQueue()
    start = problem.getStartState()
    frontier.push((start, [], 0.0), heuristic(start, problem))

    expansions = 0
    while not frontier.isEmpty() and expansions < max_expansions:
        line, actions, cost = frontier.pop()
        # Goal test on pop, not on push, so the line returned is the cheapest.
        if problem.isGoalState(line):
            return actions

        # Extend the line by every station the line rules allow.
        expansions += 1
        for next_line, station, step_cost in problem.getSuccessors(line):
            next_cost = cost + step_cost
            frontier.push((next_line, actions + [station], next_cost),
                          next_cost + heuristic(next_line, problem))

    return None


def astar_line(
    subway_map: Map,
    max_stations: int,
    *,
    start: State | None = None,
    min_radius_km: float = MIN_RADIUS_KM,
    max_turn_degrees: float = MAX_TURN_DEGREES,
    alpha: float = ALPHA,
    max_expansions: int = MAX_EXPANSIONS,
) -> AStarResult:
    """
    Return the line A* finds and its score (person-hours/day saved).
    Searches from `start` if given, otherwise from every tract, keeping the
    line that saves the most time. Raises ValueError if no full line is found.

      alpha: weight on time saved against km of track in the step cost
    """
    if max_stations < 2:
        raise ValueError("Use at least two stations")
    if alpha < 0:
        raise ValueError("alpha must not be negative")

    # Same line rules as greedy and annealing; maxRadius is the map's radius.
    rules = dict(maxRadius=subway_map.radius, minRadius=min_radius_km,
                 maxTurnDegrees=max_turn_degrees)
    search = partial(astar_search, max_expansions=max_expansions)

    # Fixed start: one search. Otherwise try every start and keep the best.
    if start is not None:
        problem = SubwayLineProblem(subway_map, start, max_stations, alpha=alpha, **rules)
        actions = search(problem, aStarHeuristic)
    else:
        problem, actions = bestStartLine(subway_map, search, max_stations,
                                         heuristic=aStarHeuristic, alpha=alpha, **rules)

    if problem is None or actions is None:
        raise ValueError(f"No {max_stations}-station line found within the expansion limit")

    line = problem.getStartState() + tuple(actions)
    return line, subway_map.evaluateLine(line)
