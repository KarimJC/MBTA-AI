import csv
import state

def parseTracts(path: str) -> list[state.State]:
    """
      path: path to csv (assumed clean)

    Returns a list of States, sorted so that states[i].id == i.
    Raises ValueError if the ids are not exactly 0..n-1.
    """
    with open(path, mode='r', encoding='utf-8', newline='') as file:
        states = [state.State(int(row["id"]), row["name"], float(row["x"]), float(row["y"]))
                  for row in csv.DictReader(file)]
    states.sort(key=lambda s: s.id)
    if [s.id for s in states] != list(range(len(states))):
        raise ValueError(f"{path}: ids must be 0..n-1 with no gaps")
    return states

def parseTrips(path, states):
    """
      path: path to trips.csv
      states: list of states returned by parseTracts

    Returns a dict mapping (origin_id, dest_id) -> average trips per day.
    A->B and B->A are separate keys; pairs not listed mean 0 trips.

    Should validate: every id exists in `states`, no origin == destination
    rows, trips is a non-negative number.
    """
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        rows = list(reader)

    for column in ('origin_id', 'dest_id', 'trips'):
        if header is None or column not in header:
            raise ValueError(f"{path} is missing the '{column}' column")

    valid_ids = {str(state.id) for state in states}
    sanitized_rows = [row for row in rows
                      if row['origin_id'].strip() in valid_ids
                      and row['dest_id'].strip() in valid_ids
                      and row['origin_id'].strip() != row['dest_id'].strip()
                      and _isNonNegativeNumber(row['trips'])]

    dropped = len(rows) - len(sanitized_rows)
    if dropped:
        print(f"Warning: dropped {dropped} invalid rows from {path}")

    travel = {}
    for row in sanitized_rows:
        key = (int(row['origin_id']), int(row['dest_id']))
        if key in travel:
          print(f'repeated entries of {key} in {path}')
        else:
          travel[key] = float(row['trips'])
    return travel


def _isNonNegativeNumber(value):
    """
    trip number needs to be greater than 0
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return number >= 0 and number != float('inf')

def parseNeighborhoods(lookupPath, neighborhoodsPath):
    """
      lookupPath: district_lookup.csv (id, tract_geoid, ...) from make build
      neighborhoodsPath: tract_neighborhoods.csv (tract_geoid, neighborhood)
                         from scripts/build_neighborhoods.py

    Returns a dict mapping district id -> neighborhood or town name, e.g.
    {69: "East Boston"}. Districts missing from either file are left out.
    """
    with open(neighborhoodsPath, newline='', encoding='utf-8') as f:
        byGeoid = {row['tract_geoid']: row['neighborhood'] for row in csv.DictReader(f)}
    with open(lookupPath, newline='', encoding='utf-8') as f:
        return {int(row['id']): byGeoid[row['tract_geoid']]
                for row in csv.DictReader(f) if row['tract_geoid'] in byGeoid}
