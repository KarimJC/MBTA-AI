"""Build a subway line with simulated annealing over a tract map."""

import math
import random
from typing import TypeAlias

from state import State
from subwayMap import Map
from subwayProblems import (MAX_TURN_DEGREES, MIN_RADIUS_KM, SubwayLineProblem)

Line: TypeAlias = tuple[State, ...]
AnnealingResult: TypeAlias = tuple[Line, float]


def _propose_line(line: Line, problem: SubwayLineProblem,
                  rng: random.Random) -> Line:
    """Return one local mutation of a fixed-start line"""
    move = rng.choice(("insert", "remove", "replace"))
    first_editable = 1
    if move == "insert":
        if len(line) == problem.maxStations:
            return line
        index = rng.randrange(first_editable, len(line) + 1)
        right = index
    else:
        if len(line) == first_editable:
            return line
        index = rng.randrange(first_editable, len(line))
        right = index + 1
    if move == "remove":
        return line[:index] + line[right:]

    before = line[index - 1] if index > 0 else None
    after = line[right] if right < len(line) else None
    anchor = before if before is not None else after
    if anchor is None:
        return line
    line_stations = set(line)
    after_neighbours = set(problem.stationsInRange(after)) if after is not None else None
    candidates = [
        station for station in problem.stationsInRange(anchor)
        if station not in line_stations
        and (after_neighbours is None or before is None or station in after_neighbours)
    ]
    if not candidates:
        return line
    return line[:index] + (rng.choice(candidates),) + line[right:]


def annealing_search(problem: SubwayLineProblem, seed=0, iterations=5000,
                     restarts=8) -> AnnealingResult:
    """Optimize one fixed-start line - return the line and person-hours saved"""
    if len(problem.getStartState()) != 1:
        raise ValueError("annealing_search requires a problem with one start station")
    if iterations < 1 or restarts < 1:
        raise ValueError("Use at least one iteration and one restart")

    initial_stations = problem.nextStations(problem.getStartState())
    if not initial_stations:
        raise ValueError("No feasible two-station line under the given constraints")

    rng = random.Random(seed)
    cooling = 0.01 ** (1 / max(1, iterations - 1))
    best_line: Line = ()
    best_score = -math.inf

    for _ in range(restarts):
        line: Line = problem.getStartState() + (rng.choice(initial_stations),)
        score = problem.subwayMap.evaluateLine(line)
        if score > best_score:
            best_line, best_score = line, score

        temperature = max(1e-12, 0.01 * problem.subwayMap.travelModel.totalWalkingHours)
        for _ in range(iterations):
            candidate = _propose_line(line, problem, rng)
            if (candidate != line
                    and 2 <= len(candidate) <= problem.maxStations
                    and problem.isValidLine(candidate)):
                candidate_score = problem.subwayMap.evaluateLine(candidate)
                improvement = candidate_score - score
                if improvement >= 0 or rng.random() < math.exp(improvement / temperature):
                    line, score = candidate, candidate_score
                    if score > best_score:
                        best_line, best_score = line, score
            temperature *= cooling

    return best_line, best_score


def best_start_annealing_line(subway_map: Map, max_stations: int, seed=0,
                              iterations=5000, restarts=8, **rules):
    """Run annealing from every tract and keep the line saving most time."""
    best_problem, best_line, best_score = None, None, -math.inf
    for index, start in enumerate(subway_map.states):
        problem = SubwayLineProblem(subway_map, start, max_stations, **rules)
        try:
            line, score = annealing_search(
                problem, seed=seed + index, iterations=iterations, restarts=restarts,
            )
        except ValueError:
            continue
        if score > best_score:
            best_problem, best_line, best_score = problem, line, score
    return best_problem, best_line, best_score


def anneal_line(subway_map: Map, max_stations: int, *, start: State | None = None,
                seed=0, iterations=5000, restarts=8,
                min_radius_km=MIN_RADIUS_KM,
                max_turn_degrees=MAX_TURN_DEGREES) -> AnnealingResult:
    """Return the best annealed line and its person-hours/day saved."""
    rules = dict(maxRadius=subway_map.radius, minRadius=min_radius_km,
                 maxTurnDegrees=max_turn_degrees)
    if max_stations < 2:
        raise ValueError("Use at least two stations")
    if start is None:
        _, line, score = best_start_annealing_line(
            subway_map, max_stations, seed=seed, iterations=iterations,
            restarts=restarts, **rules,
        )
        if line is None:
            raise ValueError("No feasible two-station line under the given constraints")
        return line, score

    problem = SubwayLineProblem(subway_map, start, max_stations, **rules)
    return annealing_search(problem, seed=seed, iterations=iterations, restarts=restarts)


annealingSearch = annealing_search
bestStartAnnealingLine = best_start_annealing_line
