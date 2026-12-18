"""Compare greedy, A* and simulated annealing across station caps, turn limits and alpha values.

Writes a text report with one table per sweep for each algorithm, and an
SVG map of the best (most time-saving) line at every point. --algorithms
picks which searches run.
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

from annealing import anneal_line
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
# algorithms to run). Greedy and annealing ignore alpha, so the alpha sweep is
# A* only.
SWEEPS = (
    ("max-stations", "Max stations", "max_stations", (5, 10, 20),
     ("greedy", "astar", "anneal")),
    ("turn-limit", "Turn limit (degrees)", "max_turn", (20, 30, 45),
     ("greedy", "astar", "anneal")),
    ("alpha", "Alpha", "alpha", (0, 30, 50, 100), ("astar",)),
)
ALGORITHM_NAMES = {"greedy": "Greedy", "astar": "A*", "anneal": "Simulated annealing"}
DEFAULT_ALGORITHMS = ("greedy", "astar")
ANNEAL_ITERATIONS = 5000
ANNEAL_RESTARTS = 8


@dataclass
class Result:
    """One run: the line found (None if there is none) and its numbers."""
    value: float
    line: tuple | None
    hours_saved: float | None
    km: float | None
    seconds: float


def run_point(subway_map, algorithm, max_stations, max_turn, alpha, seed=0,
              iterations=ANNEAL_ITERATIONS, restarts=ANNEAL_RESTARTS):
    """
    Run one algorithm with these settings and return its best line, or None.
    seed, iterations and restarts only affect annealing.
    """
    if algorithm == "anneal":
        return anneal_line(subway_map, max_stations, seed=seed, iterations=iterations,
                           restarts=restarts, min_radius_km=MIN_RADIUS_KM,
                           max_turn_degrees=max_turn)
    if algorithm == "greedy":
        return greedy_line(subway_map, max_stations, min_radius_km=MIN_RADIUS_KM,
                           max_turn_degrees=max_turn)
    return astar_line(subway_map, max_stations, min_radius_km=MIN_RADIUS_KM,
                      max_turn_degrees=max_turn, alpha=alpha)


def run_sweeps(subway_map, out_dir, sweeps=SWEEPS, log=print, neighborhoods=None,
               algorithms=DEFAULT_ALGORITHMS, seed=0, iterations=ANNEAL_ITERATIONS,
               restarts=ANNEAL_RESTARTS, basemap=None):
    """
    Run every sweep. Returns {algorithm: [(sweep, [Result, ...]), ...]} and
    writes an SVG map for every point that has a line.

      neighborhoods: optional dict tract id -> neighborhood, shown on the maps
      basemap: optional path of the picture under the maps (data/basemap.png)
      algorithms: which algorithms to run (those a sweep lists and this allows)
      seed, iterations, restarts: simulated annealing settings
    """
    results = {a: [] for a in ALGORITHM_NAMES if a in algorithms}
    for sweep in sweeps:
        slug, _, setting, values, sweep_algorithms = sweep
        for algorithm in sweep_algorithms:
            if algorithm not in results:
                continue
            rows = []
            for value in values:
                settings = dict(max_stations=DEFAULT_MAX_STATIONS,
                                max_turn=DEFAULT_TURN_DEGREES, alpha=DEFAULT_ALPHA)
                settings[setting] = value
                started = time.perf_counter()
                try:
                    line, score = run_point(subway_map, algorithm, **settings, seed=seed,
                                            iterations=iterations, restarts=restarts)
                except ValueError:  # no full line exists (for annealing, not even two stations fit)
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
                                   neighborhoods, basemap)
                log(f"{ALGORITHM_NAMES[algorithm]:6} {slug} {value:g}: "
                    + (f"{score:,.0f} h/day, {row.km:.2f} km"
                       + (f", {len(line)} stations" if algorithm == "anneal" else "")
                       if line else "no line")
                    + f" ({seconds:.1f} s)")
            results[algorithm].append((sweep, rows))
    return results


def format_table(title, rows, stations=False):
    """
    A plain-text table: the varied setting, hours saved and km for each point,
    plus the number of stations kept if stations is set.
    """
    header = (title, "Hours saved/day", "Line length (km)")
    lines = [(f"{row.value:g}",
              f"{row.hours_saved:,.0f}" if row.line else "no line",
              f"{row.km:.2f}" if row.line else "-")
             for row in rows]
    if stations:
        header += ("Stations",)
        lines = [cells + (str(len(row.line)) if row.line else "-",)
                 for cells, row in zip(lines, rows)]
    widths = [max(len(cell) for cell in column) for column in zip(header, *lines)]

    def render(cells):
        return "  ".join(cell.ljust(width) for cell, width in zip(cells, widths)).rstrip()

    return "\n".join([render(header), render(["-" * width for width in widths]),
                      *map(render, lines)])


def format_report(results, seed=0, iterations=ANNEAL_ITERATIONS, restarts=ANNEAL_RESTARTS):
    """The full report: settings, then one section for each algorithm that ran."""
    shown = [algorithm for algorithm, sweeps in results.items() if sweeps]
    names = [ALGORITHM_NAMES[algorithm] for algorithm in shown]
    if len(names) == 1:
        title = f"{names[0]} report"
    else:
        title = ", ".join(names[:-1]) + " and " + names[-1] + " comparison"
    alpha = f", alpha {DEFAULT_ALPHA:g} (A* only)," if "astar" in shown else ","
    parts = [
        title,
        "",
        f"Unless a table varies it: max stations {DEFAULT_MAX_STATIONS}, "
        f"turn limit {DEFAULT_TURN_DEGREES:g} degrees{alpha}",
        f"station spacing {MIN_RADIUS_KM:g}-{MAX_RADIUS_KM:g} km. Each point keeps the line "
        "that saves the most time across all starts.",
    ]
    if "greedy" in shown or "astar" in shown:
        parts.append("'no line' means no line with exactly that many stations fits the rules.")
    if "anneal" in shown:
        parts += [
            f"Simulated annealing: seed {seed}, {iterations} iterations and "
            f"{restarts} restarts per start.",
            "It may keep fewer stations than the cap (Stations column); "
            "'no line' means not even two stations fit the rules.",
        ]
    for algorithm in shown:
        name = ALGORITHM_NAMES[algorithm]
        parts += ["", "", name, "=" * len(name)]
        for (_, title, *_), rows in results[algorithm]:
            parts += ["", format_table(title, rows, stations=(algorithm == "anneal"))]
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Compare greedy, A* and simulated annealing across settings.")
    parser.add_argument("--tracts", default="data/processed/districts.csv")
    parser.add_argument("--trips", default="data/processed/trips.csv")
    parser.add_argument("--lookup", default="data/processed/district_lookup.csv")
    parser.add_argument("--neighborhoods", default="data/tract_neighborhoods.csv",
                        help="tract neighborhood names for the maps (skipped if missing)")
    parser.add_argument("--basemap", default="data/basemap.png",
                        help="tract and water outlines for the maps (skipped if missing)")
    parser.add_argument("--out-dir", type=Path, default=Path("output/greedy-astar-report"),
                        help="where to write report.txt and the SVG maps")
    parser.add_argument("--algorithms", nargs="+", choices=list(ALGORITHM_NAMES),
                        default=list(DEFAULT_ALGORITHMS),
                        help="which searches to run (default: greedy astar)")
    parser.add_argument("--seed", type=int, default=0,
                        help="random seed for simulated annealing")
    parser.add_argument("--iterations", type=int, default=ANNEAL_ITERATIONS,
                        help="simulated annealing iterations per restart")
    parser.add_argument("--restarts", type=int, default=ANNEAL_RESTARTS,
                        help="simulated annealing restarts per start")
    args = parser.parse_args()
    if args.iterations < 1 or args.restarts < 1:
        parser.error("--iterations and --restarts must be at least 1")

    states = parseTracts(args.tracts)
    subway_map = Map(states, parseTrips(args.trips, states), MAX_RADIUS_KM)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Neighborhood names on the maps, if both lookup files exist.
    try:
        neighborhoods = parseNeighborhoods(args.lookup, args.neighborhoods)
    except FileNotFoundError as error:
        print(f"No neighborhood names on the maps ({error.filename} not found)")
        neighborhoods = None
    # Tract and water outlines under the maps (Boston data only).
    basemap = args.basemap if args.tracts == parser.get_default("tracts") else None
    if basemap and not Path(basemap).exists():
        print(f"No basemap on the maps ({basemap} not found)")
        basemap = None

    results = run_sweeps(subway_map, args.out_dir, neighborhoods=neighborhoods, basemap=basemap,
                         algorithms=args.algorithms, seed=args.seed,
                         iterations=args.iterations, restarts=args.restarts)
    report = args.out_dir / "report.txt"
    report.write_text(format_report(results, args.seed, args.iterations, args.restarts),
                      encoding="utf-8")
    print(f"Wrote {report} and the maps in {args.out_dir}/")


if __name__ == "__main__":
    main()
