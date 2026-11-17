#!/usr/bin/env python3
"""Turn LODES commuting data into the spec files the search code reads.

Inputs
  --commutes   ma_od_main_JT01_2023.csv.gz   LODES 8 origin-destination file (block pairs)
  --crosswalk  ma_xwalk.csv.gz               LODES geography crosswalk (block -> tract, block coordinates)

Outputs (in --out-dir)
  districts.csv         id,name,x,y              (spec file 1)
  trips.csv             origin_id,dest_id,trips  (spec file 2)
  district_lookup.csv   id -> tract GEOID, latitude/longitude, residents, workplaces (traceability)
  build_metadata.json   every parameter and count, for the report and for reproducibility

Run:  python scripts/parse_data.py --commutes data/raw/ma_od_main_JT01_2023.csv.gz --crosswalk data/raw/ma_xwalk.csv.gz
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

KM_PER_DEGREE_LATITUDE = 110.540
KM_PER_DEGREE_LONGITUDE_AT_EQUATOR = 111.320
EARTH_RADIUS_KM = 6371.0

DEFAULT_OUT_DIR = "data/processed"
DEFAULT_RADIUS_KM = 5.0
DEFAULT_CENTER_LATITUDE = 42.3601  # approximate downtown Boston-ish
DEFAULT_CENTER_LONGITUDE = -71.0589

# LODES column name -> the name used in this script.
COMMUTE_COLUMNS = {
    "w_geocode": "workplace_block",
    "h_geocode": "resident_block",
    "S000": "jobs",
}
CROSSWALK_COLUMNS = {
    "tabblk2020": "block_id",
    "trct": "tract_id",
    "trctname": "tract_name",
    "ctyname": "county_name",
    "blklatdd": "block_latitude",
    "blklondd": "block_longitude",
}


# Command line
def parse_args(argv=None):
    """Read the command-line options. Returns the parsed namespace.

    vars:
      parser - the ArgumentParser that defines the options below
      commutes - path to the LODES OD file (block pairs)
      crosswalk - path to the LODES geography crosswalk
      out_dir - folder to write the four outputs into (--out-dir, default data/processed)
      radius_km - keep tracts whose point is within this distance of the center (default 5)
      center_latitude, center_longitude - center of the study area (default: downtown Boston)
    """
    parser = argparse.ArgumentParser(
        description="Build districts.csv and trips.csv from LODES data."
    )
    parser.add_argument("--commutes", required=True, help="LODES OD file (block pairs)")
    parser.add_argument("--crosswalk", required=True, help="LODES geography crosswalk")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--radius-km",
        type=float,
        default=DEFAULT_RADIUS_KM,
        help="keep tracts whose point is within this distance of the center",
    )
    parser.add_argument(
        "--center-latitude", type=float, default=DEFAULT_CENTER_LATITUDE
    )
    parser.add_argument(
        "--center-longitude", type=float, default=DEFAULT_CENTER_LONGITUDE
    )
    return parser.parse_args(argv)


# Geometry
def haversine_km(from_latitude, from_longitude, to_latitude, to_longitude):
    """Great-circle distance in km between points given in degrees."""
    radians_per_degree = math.pi / 180
    haversine_term = (
        np.sin((to_latitude - from_latitude) * radians_per_degree / 2) ** 2
        + np.cos(from_latitude * radians_per_degree)
        * np.cos(to_latitude * radians_per_degree)
        * np.sin((to_longitude - from_longitude) * radians_per_degree / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(haversine_term))


def project_xy(kept_tracts):
    """Add x, y in km: flat projection with the origin at the south-west corner of the kept tracts.

    Returns the frame and the projection parameters (for build_metadata.json).
    """
    origin_latitude = kept_tracts.latitude.min()
    origin_longitude = kept_tracts.longitude.min()
    mid_latitude = (kept_tracts.latitude.min() + kept_tracts.latitude.max()) / 2
    km_per_degree_longitude = KM_PER_DEGREE_LONGITUDE_AT_EQUATOR * math.cos(
        math.radians(mid_latitude)
    )
    kept_tracts = kept_tracts.copy()
    kept_tracts["x"] = (
        (kept_tracts.longitude - origin_longitude) * km_per_degree_longitude
    ).round(3)
    kept_tracts["y"] = (
        (kept_tracts.latitude - origin_latitude) * KM_PER_DEGREE_LATITUDE
    ).round(3)
    projection = {
        "type": "flat (equirectangular)",
        "origin_latitude": origin_latitude,
        "origin_longitude": origin_longitude,
        "km_per_degree_latitude": KM_PER_DEGREE_LATITUDE,
        "km_per_degree_longitude": km_per_degree_longitude,
    }
    return kept_tracts, projection


# Loading
def load_crosswalk(path):
    """Read the crosswalk. Geocodes stay strings; coordinates become floats."""
    crosswalk = pd.read_csv(path, dtype=str, usecols=list(CROSSWALK_COLUMNS)).rename(
        columns=CROSSWALK_COLUMNS
    )
    crosswalk["block_latitude"] = crosswalk.block_latitude.astype(float)
    crosswalk["block_longitude"] = crosswalk.block_longitude.astype(float)
    return crosswalk


def load_commutes(path):
    """Read the OD file. Geocodes MUST be read as strings."""
    return pd.read_csv(
        path,
        dtype={"w_geocode": str, "h_geocode": str},
        usecols=list(COMMUTE_COLUMNS),
    ).rename(columns=COMMUTE_COLUMNS)


# Building the tables


def assign_tracts(commutes, crosswalk):
    """Add resident_tract and workplace_tract columns.

    Uses the crosswalk's tract_id column (the LODES trct field), NOT the first
    11 digits of the block code.
    """
    tract_of_block = crosswalk.set_index("block_id")["tract_id"]
    commutes = commutes.copy()
    commutes["resident_tract"] = commutes.resident_block.map(tract_of_block)
    commutes["workplace_tract"] = commutes.workplace_block.map(tract_of_block)
    assert (
        commutes.resident_tract.notna().all() and commutes.workplace_tract.notna().all()
    ), "unmapped blocks: check crosswalk file and year"
    return commutes


def tract_points(commutes, crosswalk):
    """One row per tract: weighted mean of its blocks' points.

    A block's weight is its residents plus its workplaces.
    Tracts with no commuters fall back to the plain average of their blocks.
    """
    residents = commutes.groupby("resident_block").jobs.sum().rename("residents")
    workplaces = commutes.groupby("workplace_block").jobs.sum().rename("workplaces")
    blocks = (
        crosswalk.set_index("block_id")
        .join(residents)
        .join(workplaces)
        .fillna({"residents": 0, "workplaces": 0})
    )
    blocks["weight"] = blocks.residents + blocks.workplaces
    tract_groups = blocks.groupby("tract_id")
    total_weight = tract_groups.weight.sum()
    weighted_latitude = (blocks.block_latitude * blocks.weight).groupby(
        blocks.tract_id
    ).sum() / total_weight.replace(0, np.nan)
    weighted_longitude = (blocks.block_longitude * blocks.weight).groupby(
        blocks.tract_id
    ).sum() / total_weight.replace(0, np.nan)
    return pd.DataFrame(
        {
            "latitude": weighted_latitude.fillna(tract_groups.block_latitude.mean()),
            "longitude": weighted_longitude.fillna(tract_groups.block_longitude.mean()),
            "residents": tract_groups.residents.sum().astype(int),
            "workplaces": tract_groups.workplaces.sum().astype(int),
            "tract_name": tract_groups.tract_name.first(),
            "county_name": tract_groups.county_name.first(),
        }
    )


def select_kept_tracts(tracts, center_latitude, center_longitude, radius_km):
    """Keep tracts whose point is within the radius. Ids are 0..N-1, sorted by GEOID."""
    tracts = tracts.copy()
    tracts["distance_from_center_km"] = haversine_km(
        center_latitude,
        center_longitude,
        tracts.latitude.values,
        tracts.longitude.values,
    )
    kept_tracts = (
        tracts[tracts.distance_from_center_km <= radius_km].sort_index().copy()
    )
    kept_tracts["id"] = np.arange(len(kept_tracts))
    return kept_tracts


def build_trips(commutes, kept_tracts):
    """One-way home-to-work trips between kept tracts, on a typical workday.

    Returns the trips frame and the flow counts used in the metadata.
    """
    tract_pairs = commutes.groupby(
        ["resident_tract", "workplace_tract"], as_index=False
    ).jobs.sum()
    both_ends_kept = tract_pairs.resident_tract.isin(
        kept_tracts.index
    ) & tract_pairs.workplace_tract.isin(kept_tracts.index)
    flows_both_ends_inside = int(tract_pairs.loc[both_ends_kept, "jobs"].sum())
    same_tract = both_ends_kept & (
        tract_pairs.resident_tract == tract_pairs.workplace_tract
    )
    flows_same_tract = int(tract_pairs.loc[same_tract, "jobs"].sum())

    tract_pairs = tract_pairs[
        both_ends_kept
        & (tract_pairs.resident_tract != tract_pairs.workplace_tract)
        & (tract_pairs.jobs > 0)
    ].copy()
    trips = pd.DataFrame(
        {
            "origin_id": tract_pairs.resident_tract.map(kept_tracts["id"]).astype(int),
            "dest_id": tract_pairs.workplace_tract.map(kept_tracts["id"]).astype(int),
            "trips": tract_pairs.jobs.astype(int),
        }
    )
    trips = trips.sort_values(["origin_id", "dest_id"]).reset_index(drop=True)
    return trips, {
        "flows_both_ends_inside_incl_same_tract": flows_both_ends_inside,
        "flows_dropped_same_tract": flows_same_tract,
    }


def make_names(kept_tracts):
    """Comma-free names such as 'Tract 303.02 Suffolk'."""
    tract_number = kept_tracts.tract_name.str.replace(r"\s*\(.*$", "", regex=True)
    county = kept_tracts.county_name.str.replace(r" County.*$", "", regex=True)
    return ("Tract " + tract_number + " " + county).str.replace(",", "", regex=False)


def district_table(kept_tracts):
    """Spec file 1: id, name, x, y."""
    return kept_tracts[["id", "name", "x", "y"]].reset_index(drop=True)


def lookup_table(kept_tracts):
    """Traceability: district id to tract GEOID and the quantities behind it."""
    return kept_tracts.reset_index().rename(columns={"tract_id": "tract_geoid"})[
        [
            "id",
            "tract_geoid",
            "name",
            "latitude",
            "longitude",
            "residents",
            "workplaces",
            "distance_from_center_km",
        ]
    ]


# Validation
def validate(districts, trips, out_dir):
    """Check the spec rules. Returns a list of problems (empty when valid)."""
    problems = []
    if not (districts.id.to_numpy() == np.arange(len(districts))).all():
        problems.append("ids are not 0..N-1")
    if districts.name.duplicated().any():
        problems.append("duplicate district names")
    if districts.isna().any().any() or trips.isna().any().any():
        problems.append("blank cells")
    if (trips.origin_id == trips.dest_id).any():
        problems.append("origin equals destination")
    if (
        not trips.origin_id.isin(districts.id).all()
        or not trips.dest_id.isin(districts.id).all()
    ):
        problems.append("trip id missing from districts")
    if trips.duplicated(["origin_id", "dest_id"]).any():
        problems.append("duplicate origin-destination rows")
    if (trips.trips <= 0).any():
        problems.append("non-positive trips")
    for file_name in ("trips.csv", "districts.csv"):
        with open(os.path.join(out_dir, file_name)) as file:
            if any('"' in line for line in file):
                problems.append(f"quoted fields in {file_name}")
    return problems


def build_metadata(
    args,
    commute_rows,
    total_jobs,
    tracts,
    districts,
    trips,
    projection,
    flows,
    problems,
):
    return {
        "inputs": {
            "commutes": os.path.basename(args.commutes),
            "crosswalk": os.path.basename(args.crosswalk),
        },
        "filters": {
            "job_type": "JT01 primary jobs (from file name)",
            "part": "main: lives and works in Massachusetts",
            "year": 2023,
            "radius_km": args.radius_km,
            "center": [args.center_latitude, args.center_longitude],
            "pairs": "both ends inside the district set; origin != destination; trips > 0",
        },
        "projection": projection,
        "counts": {
            "lodes_block_pairs": commute_rows,
            "lodes_total_jobs": total_jobs,
            "tracts_in_state": int(len(tracts)),
            "districts": int(len(districts)),
            "trip_rows": int(len(trips)),
            "trips_total": int(trips.trips.sum()),
            **flows,
        },
        "validation_problems": problems,
    }


def write_csv_outputs(out_dir, districts, trips, lookup):
    districts.to_csv(os.path.join(out_dir, "districts.csv"), index=False)
    trips.to_csv(os.path.join(out_dir, "trips.csv"), index=False)
    lookup.to_csv(os.path.join(out_dir, "district_lookup.csv"), index=False)


def write_metadata(out_dir, metadata):
    with open(os.path.join(out_dir, "build_metadata.json"), "w") as file:
        json.dump(metadata, file, indent=2)


def print_summary(metadata, districts, total_jobs, flows_same_tract, flows_inside):
    counts = metadata["counts"]
    print(
        f"districts: {counts['districts']}   trip rows: {counts['trip_rows']:,}   total trips/day: {counts['trips_total']:,}"
    )
    print(
        f"share of all MA commuter flows kept: {100 * counts['trips_total'] / total_jobs:.2f}%   "
        f"same-tract flows dropped: {100 * flows_same_tract / max(flows_inside, 1):.1f}% of flows inside"
    )
    print(
        f"x range {districts.x.min():.1f}..{districts.x.max():.1f} km, "
        f"y range {districts.y.min():.1f}..{districts.y.max():.1f} km"
    )
    problems = metadata["validation_problems"]
    print("VALIDATION:", "PASSED" if not problems else problems)


# Entry point
def run(args):
    """Run the whole pipeline. Returns the process exit code.

    vars:
      crosswalk - crosswalk frame, one row per 2020 block: block_id, tract_id,
                  tract_name, county_name, block_latitude, block_longitude
      commutes - LODES OD frame, one row per resident-block/workplace-block pair:
                 resident_block, workplace_block, jobs. After assign_tracts(), also
                 resident_tract and workplace_tract, the tract GEOIDs for each pair
      commute_rows - number of block pairs in the OD file (for the metadata)
      total_jobs - sum of jobs over all block pairs, statewide (for the metadata)
      tracts - one row per tract in the state, indexed by tract GEOID: weighted
               point (latitude, longitude), residents, workplaces, names, and
               distance_from_center_km once select_kept_tracts() has run
      kept_tracts - the districts: tracts within the radius, indexed by GEOID,
                    with id (0..N-1), then x, y (km) and name
      trips - one row per kept origin-destination pair: origin_id, dest_id, trips
      flows - counts from build_trips(): flows with both ends inside, and the
              same-tract flows dropped (for the metadata)
      projection - flat-projection parameters (origin latitude/longitude, km per degree)
      districts - spec file 1 frame: id, name, x, y
      lookup - traceability frame written to district_lookup.csv
      problems - spec-rule violations found by validate(); empty when valid
      metadata - the dict written to build_metadata.json
    """
    os.makedirs(args.out_dir, exist_ok=True)

    # Load the two LODES inputs. Geocodes stay strings.
    crosswalk = load_crosswalk(args.crosswalk)
    commutes = load_commutes(args.commutes)
    commute_rows = len(commutes)
    total_jobs = int(commutes.jobs.sum())

    # Add resident and workplace tracts to each block pair.
    commutes = assign_tracts(commutes, crosswalk)

    # Weighted point for every tract in the state.
    tracts = tract_points(commutes, crosswalk)

    # Keep the tracts within the radius of the center. Ids 0..N-1 are assigned here.
    kept_tracts = select_kept_tracts(
        tracts, args.center_latitude, args.center_longitude, args.radius_km
    )

    # Tract-to-tract trips between kept districts, plus flow counts for the metadata.
    trips, flows = build_trips(commutes, kept_tracts)

    # Add x, y in km to kept_tracts, and build the comma-free district names.
    kept_tracts, projection = project_xy(kept_tracts)
    kept_tracts["name"] = make_names(kept_tracts)

    # The two spec-file frames plus the traceability lookup, written as CSVs.
    districts = district_table(kept_tracts)
    lookup = lookup_table(kept_tracts)
    write_csv_outputs(args.out_dir, districts, trips, lookup)

    # Check the spec rules against the files on disk, then record the result.
    problems = validate(districts, trips, args.out_dir)
    metadata = build_metadata(
        args,
        commute_rows,
        total_jobs,
        tracts,
        districts,
        trips,
        projection,
        flows,
        problems,
    )
    write_metadata(args.out_dir, metadata)
    print_summary(
        metadata,
        districts,
        total_jobs,
        flows["flows_dropped_same_tract"],
        flows["flows_both_ends_inside_incl_same_tract"],
    )
    return 0 if not problems else 1


def main():
    return run(parse_args())


if __name__ == "__main__":
    sys.exit(main())
