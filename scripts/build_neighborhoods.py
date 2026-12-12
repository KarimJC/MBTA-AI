"""Label each district (census tract) with its neighborhood or town.

Boston tracts get the City of Boston's neighborhood, from "Boston Neighborhood
Boundaries Approximated by 2020 Census Tracts" (data.boston.gov, PDDL).
Tracts outside Boston get their town (county subdivision) from the Census
Bureau geocoder. Each tract is placed by its Census interior point (TIGERweb
INTPTLAT/INTPTLON), which always lies inside the tract. The weighted
representative point in district_lookup.csv can fall outside its own tract
(for example across the river), so it is not used here.

Writes data/tract_neighborhoods.csv (tract_geoid,neighborhood). The file is
committed, so the search code never needs the network; rerun this script
only if the districts change.

    python3 scripts/build_neighborhoods.py
"""

import argparse
import csv
import json
import re
import subprocess
import urllib.parse
from pathlib import Path

BOSTON_NEIGHBORHOODS = ("https://gis.bostonplans.org/hosting/rest/services/Hosted/"
                        "Neighborhoods_CT20/FeatureServer/79/query")
CENSUS_GEOCODER = "https://geocoding.geo.census.gov/geocoder/geographies/coordinates"
CENSUS_TRACTS = ("https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/"
                 "Tracts_Blocks/MapServer/0/query")


def get_json(url, params):
    """GET url?params and parse the JSON. Uses curl, like scripts/fetch_raw.sh."""
    result = subprocess.run(["curl", "-sSfL", "--max-time", "60",
                             f"{url}?{urllib.parse.urlencode(params)}"],
                            capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def inside_ring(lon, lat, ring):
    """Ray casting: True if (lon, lat) is inside the closed ring of [lon, lat] points."""
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > lat) != (y2 > lat) and lon < x1 + (lat - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def inside_polygon(lon, lat, polygon):
    """A GeoJSON polygon: inside the outer ring and outside every hole."""
    outer, *holes = polygon
    return inside_ring(lon, lat, outer) and not any(inside_ring(lon, lat, h) for h in holes)


def boston_neighborhoods():
    """Returns [(name, [polygon, ...]), ...] in longitude/latitude."""
    data = get_json(BOSTON_NEIGHBORHOODS, {"where": "1=1", "outFields": "neighborhood",
                                           "outSR": 4326, "f": "geojson"})
    shapes = []
    for feature in data["features"]:
        geometry = feature["geometry"]
        polygons = ([geometry["coordinates"]] if geometry["type"] == "Polygon"
                    else geometry["coordinates"])
        shapes.append((feature["properties"]["neighborhood"], polygons))
    return shapes


def interior_points(geoids):
    """Returns {tract GEOID: (lon, lat)}, the Census interior point of each tract."""
    where = "GEOID IN ({})".format(",".join(f"'{geoid}'" for geoid in geoids))
    data = get_json(CENSUS_TRACTS, {"where": where, "outFields": "GEOID,INTPTLAT,INTPTLON",
                                    "returnGeometry": "false", "f": "json"})
    return {f["attributes"]["GEOID"]: (float(f["attributes"]["INTPTLON"]),
                                       float(f["attributes"]["INTPTLAT"]))
            for f in data["features"]}


def town_of(lon, lat):
    """The county subdivision (town) at a point, e.g. 'Cambridge'."""
    data = get_json(CENSUS_GEOCODER, {"x": lon, "y": lat, "benchmark": "Public_AR_Current",
                                      "vintage": "Current_Current", "layers": "County Subdivisions",
                                      "format": "json"})
    name = data["result"]["geographies"]["County Subdivisions"][0]["NAME"]
    return re.sub(r" (city|town|Town city)$", "", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lookup", default="data/processed/district_lookup.csv")
    parser.add_argument("--out", type=Path, default=Path("data/tract_neighborhoods.csv"))
    args = parser.parse_args()

    shapes = boston_neighborhoods()
    with open(args.lookup, newline="", encoding="utf-8") as file:
        tracts = list(csv.DictReader(file))

    points = interior_points([tract["tract_geoid"] for tract in tracts])
    missing = [tract["tract_geoid"] for tract in tracts if tract["tract_geoid"] not in points]
    if missing:
        raise SystemExit(f"No Census interior point for tracts {missing}")

    rows = []
    for tract in tracts:
        lon, lat = points[tract["tract_geoid"]]
        name = next((name for name, polygons in shapes
                     if any(inside_polygon(lon, lat, p) for p in polygons)), None)
        rows.append((tract["tract_geoid"], name or town_of(lon, lat)))

    with open(args.out, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("tract_geoid", "neighborhood"))
        writer.writerows(rows)
    print(f"Wrote {len(rows)} tracts to {args.out}")


if __name__ == "__main__":
    main()
