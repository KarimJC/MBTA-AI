"""Tests for the greedy, A* and annealing sweep report (src/report_comparison.py)."""

import sys
import tempfile
import unittest
from pathlib import Path

# Make the modules in src/ and tests/ importable when run with `make test`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from annealing import anneal_line  # noqa: E402
from astar import astar_line  # noqa: E402
from greedy import greedy_line  # noqa: E402
from dataParser import parseNeighborhoods  # noqa: E402
from report_comparison import (  # noqa: E402
    DEFAULT_TURN_DEGREES, MIN_RADIUS_KM, format_report, format_table, run_point, run_sweeps,
)
from test_astar import small_map  # noqa: E402
from util import lineLength  # noqa: E402

# Small sweeps for the 5 x 5 test map. 30 stations never fit, and neither
# does the default 10 stations used while alpha varies, so both "no line"
# cases are covered.
SWEEPS = (
    ("max-stations", "Max stations", "max_stations", (3, 4, 30), ("greedy", "astar")),
    ("alpha", "Alpha", "alpha", (0, 100), ("astar",)),
)

ANNEAL_SWEEPS = (
    ("max-stations", "Max stations", "max_stations", (3, 4, 30),
     ("greedy", "astar", "anneal")),
    ("alpha", "Alpha", "alpha", (0, 100), ("astar",)),
)
ITERATIONS = 50
RESTARTS = 1
SEED = 3


class ReportComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.map = small_map()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out_dir = Path(cls.tmp.name)
        # Name every tract so the maps can be checked for neighborhood labels.
        cls.neighborhoods = {s.id: f"Place {s.id}" for s in cls.map.states}
        cls.results = run_sweeps(cls.map, cls.out_dir, SWEEPS, log=lambda *_: None,
                                 neighborhoods=cls.neighborhoods)
        cls.report = format_report(cls.results)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def rows(self, algorithm, slug):
        return next(rows for (sweep, rows) in self.results[algorithm] if sweep[0] == slug)

    def test_rows_match_direct_runs(self):
        # Each row holds the line greedy_line / astar_line return, with its
        # time saved and length.
        for algorithm, run in (("greedy", greedy_line), ("astar", astar_line)):
            for row in self.rows(algorithm, "max-stations"):
                if row.value == 30:
                    self.assertIsNone(row.line)
                    continue
                line, score = run(self.map, int(row.value))
                self.assertEqual(row.line, line)
                self.assertAlmostEqual(row.hours_saved, score)
                self.assertAlmostEqual(row.km, lineLength(line))

    def test_alpha_sweep_is_astar_only(self):
        self.assertEqual([sweep[0] for sweep, _ in self.results["greedy"]], ["max-stations"])
        self.assertEqual([sweep[0] for sweep, _ in self.results["astar"]],
                         ["max-stations", "alpha"])

    def test_map_for_every_point_with_a_line(self):
        for algorithm, sweeps in self.results.items():
            for (slug, *_), rows in sweeps:
                for row in rows:
                    path = self.out_dir / f"{algorithm}-{slug}-{row.value:g}.svg"
                    self.assertEqual(path.exists(), row.line is not None, path.name)

    def test_maps_show_neighborhoods(self):
        # Each station in the list reads "<number>. <neighborhood> · <tract name>".
        for row in self.rows("astar", "max-stations"):
            if row.line is None:
                continue
            svg = (self.out_dir / f"astar-max-stations-{row.value:g}.svg").read_text()
            for number, station in enumerate(row.line, 1):
                self.assertIn(f"{number}. Place {station.id} · {station.name}", svg)

    def test_parse_neighborhoods(self):
        lookup = self.out_dir / "lookup.csv"
        names = self.out_dir / "names.csv"
        lookup.write_text("id,tract_geoid,name\n0,250250001,a\n1,250250002,b\n")
        names.write_text("tract_geoid,neighborhood\n250250001,East Boston\n")
        # Tract 1 has no name in names.csv, so it is left out.
        self.assertEqual(parseNeighborhoods(lookup, names), {0: "East Boston"})

    def test_report_has_separate_sections(self):
        greedy_part, astar_part = self.report.split("\nA*\n==")
        self.assertIn("\nGreedy\n======", greedy_part)
        self.assertNotIn("Alpha", greedy_part)
        self.assertIn("Max stations", astar_part)
        self.assertIn("Alpha", astar_part)
        self.assertIn("no line", self.report)

    def test_table_columns(self):
        table = format_table("Max stations", self.rows("greedy", "max-stations"))
        header, rule, *body = table.splitlines()
        self.assertIn("Hours saved/day", header)
        self.assertIn("Line length (km)", header)
        self.assertEqual(len(body), 3)
        self.assertTrue(body[-1].startswith("30"))
        self.assertIn("no line", body[-1])


class AnnealReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.map = small_map()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out_dir = Path(cls.tmp.name)
        cls.neighborhoods = {s.id: f"Place {s.id}" for s in cls.map.states}
        cls.results = run_sweeps(cls.map, cls.out_dir, ANNEAL_SWEEPS, log=lambda *_: None,
                                 neighborhoods=cls.neighborhoods, algorithms=("anneal",),
                                 seed=SEED, iterations=ITERATIONS, restarts=RESTARTS)
        cls.report = format_report(cls.results, seed=SEED, iterations=ITERATIONS,
                                   restarts=RESTARTS)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def rows(self):
        return next(rows for (sweep, rows) in self.results["anneal"]
                    if sweep[0] == "max-stations")

    def test_only_selected_algorithms_run(self):
        self.assertEqual(list(self.results), ["anneal"])
        self.assertEqual([sweep[0] for sweep, _ in self.results["anneal"]], ["max-stations"])
        names = [path.name for path in self.out_dir.glob("*.svg")]
        self.assertFalse([n for n in names if n.startswith(("greedy-", "astar-"))], names)

    def test_rows_match_direct_runs(self):
        for row in self.rows():
            line, score = anneal_line(self.map, int(row.value), seed=SEED,
                                      iterations=ITERATIONS, restarts=RESTARTS,
                                      min_radius_km=MIN_RADIUS_KM,
                                      max_turn_degrees=DEFAULT_TURN_DEGREES)
            self.assertEqual(row.line, line)
            self.assertAlmostEqual(row.hours_saved, score)
            self.assertAlmostEqual(row.km, lineLength(line))

    def test_lines_may_be_shorter_than_cap(self):
        for row in self.rows():
            self.assertIsNotNone(row.line, row.value)
            self.assertGreaterEqual(len(row.line), 2)
            self.assertLessEqual(len(row.line), row.value)

    def test_map_for_every_point(self):
        for row in self.rows():
            path = self.out_dir / f"anneal-max-stations-{row.value:g}.svg"
            self.assertTrue(path.exists(), path.name)
            svg = path.read_text()
            for number, station in enumerate(row.line, 1):
                self.assertIn(f"{number}. Place {station.id} · {station.name}", svg)

    def test_report_text(self):
        self.assertTrue(self.report.startswith("Simulated annealing report\n"))
        self.assertIn("\nSimulated annealing\n===================", self.report)
        self.assertIn(f"seed {SEED}", self.report)
        self.assertIn("Stations", self.report)
        for text in ("alpha", "(A* only)", "\nGreedy\n", "exactly that many stations"):
            self.assertNotIn(text, self.report)

    def test_stations_column_only_for_anneal(self):
        rows = self.rows()
        header, _, *body = format_table("Max stations", rows, stations=True).splitlines()
        self.assertTrue(header.endswith("Stations"))
        self.assertEqual(len(body), len(rows))
        for line, row in zip(body, rows):
            self.assertTrue(line.endswith(str(len(row.line))), line)
        self.assertNotIn("Stations", format_table("Max stations", rows, stations=False))

    def test_run_point_anneal_uses_seed(self):
        expected = anneal_line(self.map, 4, seed=SEED, iterations=ITERATIONS,
                               restarts=RESTARTS, min_radius_km=MIN_RADIUS_KM,
                               max_turn_degrees=45.0)
        actual = run_point(self.map, "anneal", 4, 45.0, 1.0, seed=SEED,
                           iterations=ITERATIONS, restarts=RESTARTS)
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
