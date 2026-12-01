"""Optimize one subway line over an existing tract map."""

import math
import random
from typing import TypeAlias

from state import State
from subwayMap import Map
from subwayProblems import SubwayLineProblem
from util import distance, lineLength


MAX_TURN_DEGREES = 30.0
Line: TypeAlias = tuple[State, ...]
AnnealingResult: TypeAlias = tuple[Line, float]


def turn_degrees(previous: State, station: State, following: State) -> float:
    """Return the change from incoming to outgoing heading in degrees (absolute value)."""
    incoming_x = station.x - previous.x
    incoming_y = station.y - previous.y
    outgoing_x = following.x - station.x
    outgoing_y = following.y - station.y
    cross = incoming_x * outgoing_y - incoming_y * outgoing_x
    dot = incoming_x * outgoing_x + incoming_y * outgoing_y
    return math.degrees(math.atan2(abs(cross), dot))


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
    max_length: float | None = None,
    *,
    start: State | None = None,
    seed: int = 0,
    iterations: int = 5000,
    restarts: int = 8,
) -> AnnealingResult:
    """Return the best feasible line found, or raise if no line can be seeded."""
    if max_stations < 2 or iterations < 1 or restarts < 1:
        raise ValueError("Use at least two stations, one iteration, and one restart")

    rng = random.Random(seed)
    neighbors: dict[State, tuple[State, ...]] = {
        station: tuple(
            neighbor for neighbor in subway_map.getSuccessors(station)
            if station.getLocation() != neighbor.getLocation()
            and (max_length is None or distance(station, neighbor) <= max_length)
        )
        for station in subway_map.states
    }
    starts = subway_map.states if start is None else (start,)
    starts = [station for station in starts if neighbors[station]]
    if not starts:
        raise ValueError("No feasible two-station line under the given constraints")

    typical_demand = sum(subway_map.travel.values()) / max(1, len(subway_map.travel))
    initial_temperature = max(1.0, 4 * typical_demand)
    cooling = 0.01 ** (1 / max(1, iterations - 1))
    scorer = SubwayLineProblem(subway_map, starts[0], subway_map.radius,
                               max_stations, max_length)
    best_line: Line = ()
    best_score: float = -math.inf

    for _ in range(restarts):
        first = rng.choice(starts)
        line: Line = (first, rng.choice(neighbors[first]))
        score = scorer.evaluateLine(line)
        if score > best_score:
            best_line, best_score = line, score

        temperature = initial_temperature
        for _ in range(iterations):
            candidate: Line = propose_line(line, neighbors, max_stations, start is not None, rng)
            if (
                candidate != line
                and len(candidate) >= 2
                and all(b in neighbors[a] for a, b in zip(candidate, candidate[1:]))
                and all(
                    turn_degrees(a, b, c) <= MAX_TURN_DEGREES + 1e-9
                    for a, b, c in zip(candidate, candidate[1:], candidate[2:])
                )
                and (max_length is None or lineLength(candidate) <= max_length)
            ):
                candidate_score = scorer.evaluateLine(candidate)
                change = candidate_score - score
                if change >= 0 or rng.random() < math.exp(change / temperature):
                    line, score = candidate, candidate_score
                    if score > best_score:
                        best_line, best_score = line, score
            temperature *= cooling

    return best_line, best_score
