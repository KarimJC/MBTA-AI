"""Tests for A* search (src/astar.py) on a small random map."""

import random
import sys
import unittest
from pathlib import Path

# Make the modules in src/ importable when run with `make test`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from astar import astar_line, astar_search  # noqa: E402
from state import State  # noqa: E402
from subwayMap import Map  # noqa: E402
from subwayProblems import SubwayLineProblem, aStarHeuristic  # noqa: E402

MAX_STATIONS = 5
RADIUS_KM = 1.5
TURN_DEGREES = 45.0


def small_map(seed=0, size=5):
    """A size x size grid of tracts about 1 km apart, jittered, with random trips."""
    rng = random.Random(seed)
    states = [State(i, f"t{i}", (i % size) + rng.uniform(-0.25, 0.25),
                    (i // size) + rng.uniform(-0.25, 0.25))
              for i in range(size * size)]
    travel = {(a.id, b.id): float(rng.randint(0, 50))
              for a in states for b in states if a.id != b.id}
    return Map(states, travel, RADIUS_KM)


def problem_for(subway_map, start_id, alpha=1.0):
    return SubwayLineProblem(subway_map, subway_map.getState(start_id), MAX_STATIONS,
                             maxRadius=RADIUS_KM, maxTurnDegrees=TURN_DEGREES, alpha=alpha)


def full_lines(problem, line=None):
    """Every line of maxStations stations reachable from `line` (brute force)."""
    line = line or problem.getStartState()
    if problem.isGoalState(line):
        return [line]
    return [full for station in problem.nextStations(line)
            for full in full_lines(problem, line + (station,))]


def line_cost(problem, line):
    """Total step cost of `line`, from its first station."""
    return sum(problem.getStepCost(line[:i], line[i]) for i in range(1, len(line)))


class AStarSearchTest(unittest.TestCase):
    def setUp(self):
        self.map = small_map()
        # Starts with at least one full line, so the tests have something to find.
        self.starts = [s.id for s in self.map.states
                       if full_lines(problem_for(self.map, s.id))]
        self.assertTrue(self.starts, "test map has no full line")

    def test_finds_cheapest_line(self):
        # A* returns the full line with the lowest total cost, for several alphas.
        for alpha in (0.0, 1.0, 50.0):
            for start_id in self.starts:
                problem = problem_for(self.map, start_id, alpha)
                actions = astar_search(problem)
                found = problem.getCostOfActions(actions)
                best = min(line_cost(problem, line) for line in full_lines(problem))
                self.assertAlmostEqual(found, best, places=9,
                                       msg=f"start {start_id}, alpha {alpha}")

    def test_line_follows_rules(self):
        # The line has exactly maxStations stations and obeys spacing and turn rules.
        for start_id in self.starts:
            problem = problem_for(self.map, start_id)
            line = problem.getStartState() + tuple(astar_search(problem))
            self.assertEqual(len(line), MAX_STATIONS)
            self.assertTrue(problem.isValidLine(line))

    def test_heuristic_admissible_and_consistent(self):
        # h never exceeds the true cheapest remaining cost, and never drops by
        # more than a step's cost. Checked on every partial line of the tree.
        for start_id in self.starts:
            problem = problem_for(self.map, start_id)
            frontier = [problem.getStartState()]
            while frontier:
                line = frontier.pop()
                h = aStarHeuristic(line, problem)
                self.assertGreaterEqual(h, 0.0)
                completions = full_lines(problem, line)
                if completions:
                    cheapest = min(line_cost(problem, full) - line_cost(problem, line)
                                   for full in completions)
                    self.assertLessEqual(h, cheapest + 1e-9)
                for next_line, _, step_cost in problem.getSuccessors(line):
                    self.assertLessEqual(h, step_cost + aStarHeuristic(next_line, problem) + 1e-9)
                    frontier.append(next_line)

    def test_expansion_limit(self):
        # With no room to expand, the search gives up instead of returning a line.
        problem = problem_for(self.map, self.starts[0])
        self.assertIsNone(astar_search(problem, max_expansions=0))

    def test_no_full_line_returns_none(self):
        # A start with no full line (if the map has one) returns None.
        dead = [s.id for s in self.map.states if s.id not in self.starts]
        if not dead:
            self.skipTest("every start has a full line")
        self.assertIsNone(astar_search(problem_for(self.map, dead[0])))


class AStarLineTest(unittest.TestCase):
    def setUp(self):
        self.map = small_map()

    def test_best_start_saves_most_time(self):
        # Without a start, astar_line keeps the start whose A* line saves the most time.
        line, score = astar_line(self.map, MAX_STATIONS, max_turn_degrees=TURN_DEGREES)
        self.assertAlmostEqual(score, self.map.evaluateLine(line))
        for start in self.map.states:
            problem = problem_for(self.map, start.id)
            actions = astar_search(problem)
            if actions is not None:
                other = problem.getStartState() + tuple(actions)
                self.assertGreaterEqual(score, self.map.evaluateLine(other) - 1e-9)

    def test_fixed_start(self):
        start = self.map.getState(small_map_start(self.map))
        line, _ = astar_line(self.map, MAX_STATIONS, start=start,
                             max_turn_degrees=TURN_DEGREES)
        self.assertEqual(line[0], start)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            astar_line(self.map, 1)
        with self.assertRaises(ValueError):
            astar_line(self.map, MAX_STATIONS, alpha=-1)
        with self.assertRaises(ValueError):
            astar_line(self.map, MAX_STATIONS, max_turn_degrees=TURN_DEGREES, max_expansions=0)


def small_map_start(subway_map):
    """The first tract that has a full line."""
    return next(s.id for s in subway_map.states if full_lines(problem_for(subway_map, s.id)))


if __name__ == "__main__":
    unittest.main()
