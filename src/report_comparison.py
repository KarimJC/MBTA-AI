"""Compare greedy and A* across station caps, turn limits and alpha values.

Writes a text report with one table per sweep for each algorithm, and an
SVG map of the best (most time-saving) line at every point.
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

from astar import astar_line
from dataParser import parseNeighborhoods, parseTracts, parseTrips
from greedy import greedy_line
from line_svg import write_line_svg
from subwayMap import Map
from subwayProblems import ALPHA, MAX_TURN_DEGREES, MIN_RADIUS_KM
from util import lineLength

# Settings held fixed while another one is varied.
DEFAULT_MAX_STATIONS = 10
DEFAULT_TURN_DEGREES = MAX_TURN_DEGREES
DEFAULT_ALPHA = ALPHA
MAX_RADIUS_KM = 1.5

# Each sweep: (name used in file names, table title, setting varied, values,
# algorithms to run). Greedy ignores alpha, so the alpha sweep is A* only.
SWEEPS = (
    ("max-stations", "Max stations", "max_stations", (5, 10, 20), ("greedy", "astar")),
    ("turn-limit", "Turn limit (degrees)", "max_turn", (20, 30, 45), ("greedy", "astar")),
    ("alpha", "Alpha", "alpha", (0, 30, 50, 100), ("astar",)),
)
ALGORITHM_NAMES = {"greedy": "Greedy", "astar": "A*"}


@dataclass
class Result:
    """One run: the line found (None if there is none) and its numbers."""
    value: float
    line: tuple | None
    hours_saved: float | None
    km: float | None
    seconds: float


def run_point(subway_map, algorithm, max_stations, max_turn, alpha):
    """Run one algorithm with these settings and return its best line, or None."""
    if algorithm == "greedy":
        return greedy_line(subway_map, max_stations, min_radius_km=MIN_RADIUS_KM,
                           max_turn_degrees=max_turn)
    return astar_line(subway_map, max_stations, min_radius_km=MIN_RADIUS_KM,
                      max_turn_degrees=max_turn, alpha=alpha)


def run_sweeps(subway_map, out_dir, sweeps=SWEEPS, log=print, neighborhoods=None):
    """
    Run every sweep. Returns {algorithm: [(sweep, [Result, ...]), ...]} and
    writes an SVG map for every point that has a line.

      neighborhoods: optional dict tract id -> neighborhood, shown on the maps
    """
    results = {algorithm: [] for algorithm in ALGORITHM_NAMES}
    for sweep in sweeps:
        slug, _, setting, values, algorithms = sweep
        for algorithm in algorithms:
            rows = []
            for value in values:
                settings = dict(max_stations=DEFAULT_MAX_STATIONS,
                                max_turn=DEFAULT_TURN_DEGREES, alpha=DEFAULT_ALPHA)
                settings[setting] = value
                started = time.perf_counter()
                try:
                    line, score = run_point(subway_map, algorithm, **settings)
                except ValueError:  # no full line exists under these settings
                    line, score = None, None
                seconds = time.perf_counter() - started
                row = Result(value, line, score, lineLength(line) if line else None, seconds)
                rows.append(row)

                # Map of the best line at this point.
                if line is not None:
                    path = out_dir / f"{algorithm}-{slug}-{value:g}.svg"
                    write_line_svg(path, subway_map.states, line, score,
                                   f"person-hours/day saved · {ALGORITHM_NAMES[algorithm]}, "
                                   f"{slug.replace('-', ' ')} {value:g}",
                                   neighborhoods)
                log(f"{ALGORITHM_NAMES[algorithm]:6} {slug} {value:g}: "
                    + (f"{score:,.0f} h/day, {row.km:.2f} km" if line else "no line")
                    + f" ({seconds:.1f} s)")
            results[algorithm].append((sweep, rows))
    return results


def format_table(title, rows):
    """A plain-text table: the varied setting, hours saved and km for each point."""
    header = (title, "Hours saved/day", "Line length (km)")
    lines = [(f"{row.value:g}",
              f"{row.hours_saved:,.0f}" if row.line else "no line",
              f"{row.km:.2f}" if row.line else "-")
             for row in rows]
    widths = [max(len(cell) for cell in column) for column in zip(header, *lines)]

    def render(cells):
        return "  ".join(cell.ljust(width) for cell, width in zip(cells, widths)).rstrip()

    return "\n".join([render(header), render(["-" * width for width in widths]),
                      *map(render, lines)])


def format_report(results):
    """The full report: settings, then a greedy section and an A* section."""
    parts = [
        "Greedy and A* comparison",
        "",
        f"Unless a table varies it: max stations {DEFAULT_MAX_STATIONS}, "
        f"turn limit {DEFAULT_TURN_DEGREES:g} degrees, alpha {DEFAULT_ALPHA:g} (A* only),",
        f"station spacing {MIN_RADIUS_KM:g}-{MAX_RADIUS_KM:g} km. Each point keeps the line "
        "that saves the most time across all starts.",
        "'no line' means no line with exactly that many stations fits the rules.",
    ]
    for algorithm, sweeps in results.items():
        if not sweeps:
            continue
        name = ALGORITHM_NAMES[algorithm]
        parts += ["", "", name, "=" * len(name)]
        for (_, title, *_), rows in sweeps:
            parts += ["", format_table(title, rows)]
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Compare greedy and A* across settings.")
    parser.add_argument("--tracts", default="data/processed/districts.csv")
    parser.add_argument("--trips", default="data/processed/trips.csv")
    parser.add_argument("--lookup", default="data/processed/district_lookup.csv")
    parser.add_argument("--neighborhoods", default="data/tract_neighborhoods.csv",
                        help="tract neighborhood names for the maps (skipped if missing)")
    parser.add_argument("--out-dir", type=Path, default=Path("output/greedy-astar-report"),
                        help="where to write report.txt and the SVG maps")
    args = parser.parse_args()

    states = parseTracts(args.tracts)
    subway_map = Map(states, parseTrips(args.trips, states), MAX_RADIUS_KM)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Neighborhood names on the maps, if both lookup files exist.
    try:
        neighborhoods = parseNeighborhoods(args.lookup, args.neighborhoods)
    except FileNotFoundError as error:
        print(f"No neighborhood names on the maps ({error.filename} not found)")
        neighborhoods = None

    results = run_sweeps(subway_map, args.out_dir, neighborhoods=neighborhoods)
    report = args.out_dir / "report.txt"
    report.write_text(format_report(results), encoding="utf-8")
    print(f"Wrote {report} and the maps in {args.out_dir}/")


if __name__ == "__main__":
    main()
