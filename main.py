import argparse
import math
from pathlib import Path

from annealing import anneal_line
from dataParser import parseTracts, parseTrips
from line_svg import write_line_svg
from subwayMap import Map
from util import lineLength


def main():
    parser = argparse.ArgumentParser(description="Optimize a proposed Boston subway line.")
    parser.add_argument("--tracts", default="data/processed/districts.csv")
    parser.add_argument("--trips", default="data/processed/trips.csv")
    parser.add_argument("--start", type=int, help="fix the first station to this tract ID")
    parser.add_argument("--radius", type=float, default=1.5, help="maximum station spacing in km")
    parser.add_argument("--max-stations", type=int, default=10)
    parser.add_argument("--max-length", type=float, help="maximum total straight-line length in km")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=5000, help="proposals per restart")
    parser.add_argument("--restarts", type=int, default=8)
    parser.add_argument("--svg", type=Path, help="write the route map to this path")
    args = parser.parse_args()

    for flag, value in (("--radius", args.radius), ("--max-length", args.max_length)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"{flag} must be finite and positive")

    try:
        states = parseTracts(args.tracts)
        travel = parseTrips(args.trips, states)
        if args.start is not None and not 0 <= args.start < len(states):
            parser.error("--start must be a tract ID from the input data")
        subway_map = Map(None, states, travel, args.radius)
        start = subway_map.getState(args.start) if args.start is not None else None
        line, score = anneal_line(
            subway_map, args.max_stations, args.max_length, start=start,
            seed=args.seed, iterations=args.iterations, restarts=args.restarts,
        )
        if args.svg is not None:
            write_line_svg(args.svg, states, line, score)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(" -> ".join(str(station) for station in line))
    print(f"{score:,.0f} commute trips/day between station tracts, "
          f"{lineLength(line):.2f} km, {len(line)} stations")


if __name__ == "__main__":
    main()
