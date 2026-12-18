import argparse
import math
from pathlib import Path

from annealing import anneal_line
from astar import MAX_EXPANSIONS as ASTAR_MAX_EXPANSIONS, astar_line
from greedy import MAX_EXPANSIONS as GREEDY_MAX_EXPANSIONS, greedy_line
from qlearning import EPISODES, FEATURE_NAMES, rl_line
from subwayProblems import ALPHA, MAX_TURN_DEGREES, MIN_RADIUS_KM
from dataParser import parseNeighborhoods, parseTracts, parseTrips
from line_svg import write_line_svg
from subwayMap import Map
from util import lineLength

NEIGHBORHOODS = "data/tract_neighborhoods.csv"  # from scripts/build_neighborhoods.py
BASEMAP = "data/basemap.png"                    # Census TIGER tracts and water
ALGORITHM_NAMES = {"anneal": "Annealing", "greedy": "Greedy", "astar": "A*",
                   "rl": "Q-learning"}


def main():
    parser = argparse.ArgumentParser(description="Optimize a proposed Boston subway line.")
    parser.add_argument("--algorithm", choices=("anneal", "greedy", "astar", "rl"), default="anneal",
                        help="search method (default: anneal)")
    parser.add_argument("--tracts", default="data/processed/districts.csv")
    parser.add_argument("--trips", default="data/processed/trips.csv")
    parser.add_argument("--start", type=int, help="fix the first station to this tract ID")
    parser.add_argument("--max-radius", type=float, default=1.5, help="maximum station spacing in km")
    parser.add_argument("--min-radius", type=float, default=MIN_RADIUS_KM,
                        help="minimum station spacing in km")
    parser.add_argument("--max-turn", type=float, default=MAX_TURN_DEGREES,
                        help="maximum turn at a station in degrees")
    parser.add_argument("--max-stations", type=int, default=10)
    parser.add_argument("--max-expansions", type=int,
                        help="greedy/astar: lines expanded per start before giving up "
                             f"(default: {GREEDY_MAX_EXPANSIONS} greedy, {ASTAR_MAX_EXPANSIONS} astar)")
    parser.add_argument("--alpha", type=float, default=ALPHA,
                        help="astar: weight on time saved against km of track")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=5000, help="proposals per restart")
    parser.add_argument("--restarts", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=EPISODES,
                        help=f"rl: training episodes (default: {EPISODES})")
    parser.add_argument("--curve", type=Path,
                        help="rl: write each training episode's return to this CSV")
    parser.add_argument("--svg", type=Path,
                        help="write the route map to this path, e.g. output/line.svg")
    args = parser.parse_args()

    for flag, value in (("--max-radius", args.max_radius), ("--min-radius", args.min_radius)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"{flag} must be finite and positive")
    if args.max_expansions is not None and args.max_expansions < 1:
        parser.error("--max-expansions must be at least 1")
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if not math.isfinite(args.alpha) or args.alpha < 0:
        parser.error("--alpha must be finite and not negative")

    try:
        states = parseTracts(args.tracts)
        travel = parseTrips(args.trips, states)
        if args.start is not None and not 0 <= args.start < len(states):
            parser.error("--start must be a tract ID from the input data")
        subway_map = Map(states, travel, args.max_radius)
        start = subway_map.getState(args.start) if args.start is not None else None
        # Run the chosen algorithm. All score lines with subway_map.evaluateLine
        # (person-hours/day saved compared with everyone walking).
        if args.algorithm == "greedy":
            line, score = greedy_line(
                subway_map, args.max_stations, start=start,
                min_radius_km=args.min_radius, max_turn_degrees=args.max_turn,
                max_expansions=args.max_expansions or GREEDY_MAX_EXPANSIONS,
            )
        elif args.algorithm == "astar":
            line, score = astar_line(
                subway_map, args.max_stations, start=start,
                min_radius_km=args.min_radius, max_turn_degrees=args.max_turn,
                alpha=args.alpha,
                max_expansions=args.max_expansions or ASTAR_MAX_EXPANSIONS,
            )
        elif args.algorithm == "rl":
            line, score, training = rl_line(
                subway_map, args.max_stations, start=start, seed=args.seed,
                episodes=args.episodes,
                min_radius_km=args.min_radius, max_turn_degrees=args.max_turn,
            )
            print("Learned weights: " + ", ".join(
                f"{name} {weight:+.2f}" for name, weight in zip(FEATURE_NAMES, training.weights)))
            if args.curve is not None:
                args.curve.parent.mkdir(parents=True, exist_ok=True)
                args.curve.write_text("episode,return_percent\n" + "".join(
                    f"{i},{r:.4f}\n" for i, r in enumerate(training.returns, 1)))
        else:
            line, score = anneal_line(
                subway_map, args.max_stations, start=start,
                seed=args.seed, iterations=args.iterations, restarts=args.restarts,
                min_radius_km=args.min_radius, max_turn_degrees=args.max_turn,
            )
        walk_minutes = subway_map.averageTravelMinutes()
        line_minutes = subway_map.averageTravelMinutes(line)
        score_label = (f"person-hours/day saved · average commute {line_minutes:.1f} min "
                       f"(walking only: {walk_minutes:.1f} min)")
        if args.svg is not None:
            map_label = f"{score_label} · {ALGORITHM_NAMES[args.algorithm]}"
            # Neighborhood names and the basemap belong to the Boston data only.
            boston = args.tracts == parser.get_default("tracts")
            neighborhoods = (parseNeighborhoods("data/processed/district_lookup.csv",
                                                NEIGHBORHOODS) if boston else None)
            basemap = BASEMAP if boston and Path(BASEMAP).exists() else None
            write_line_svg(args.svg, states, line, score, map_label,
                           neighborhoods=neighborhoods, basemap=basemap)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(" -> ".join(str(station) for station in line))
    print(f"{score:,.0f} {score_label}, "
          f"{lineLength(line):.2f} km, {len(line)} stations")


if __name__ == "__main__":
    main()
