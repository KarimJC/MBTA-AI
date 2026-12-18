# MBTA-AI

Plan a new Boston subway line from scratch using search over
census tracts and the travel demand between them.

CS 4100 final project (team MBTAI: Luis Sarmiento, Hanning Lu, Karim Camara). The existing MBTA lines are not part of the model yet.


### Data format

`districts.csv`: `id,name,x,y` (x and y in km). `trips.csv`: `origin_id,dest_id,trips`
(average trips per day, directed; missing pairs count as 0).

```bash
python src/main.py --seed 0 --svg output/proposed-line.svg              # simulated annealing
python src/main.py --algorithm greedy --svg output/greedy-line.svg      # greedy search
python src/main.py --algorithm astar --svg output/astar-line.svg        # A* search
python src/main.py --algorithm rl --svg output/rl-line.svg              # approximate Q-learning
```

The optimizer defaults to the Boston data in `data/processed/` (run `make build` first; `make anneal` does this automatically). Every algorithm
uses the same objective (`travelTimeModel.py`): the demand-weighted average
commute, over all tract pairs, of door-to-door travel time. Each commuter
either walks straight to work or walks to a station, waits, rides, and walks
from another station, whichever is faster, using the best pair of stations.
Assumed speeds: walking 3 km/h, train 20 km/h, a 5 minute wait per trip and
0.5 minutes stopped at each intermediate station. Searches maximize the
equivalent person-hours/day saved compared with everyone walking; the output
reports both, plus the walking-only average for comparison. Distances are
straight lines between tract representative points.
Each interior station allows up to a 30° change in heading. Straight ahead is
0° and a reversal is 180°.

Use `--max-radius` and `--min-radius` to set the maximum and minimum station
spacing (1.5 km and 0.8 km by default), `--max-turn` to set the turn limit
(30° by default), and `--max-stations` to set the station limit (10 by
default). Use `--start` to fix the first station by tract ID, and
`--seed`, `--iterations`, and `--restarts` to control the annealing run.
Annealing's starting temperature is 1% of the person-hours/day everyone
would spend walking (`INITIAL_TEMPERATURE_SHARE` in `annealing.py`).

`--algorithm greedy` runs greedy best-first search (`greedy.py`) instead. From
each start it keeps extending the line that leaves the least walking time
unsaved, backing up when a line dead-ends, and keeps the start whose line
saves the most person-hours per day (`travelTimeModel.py`). Use
`--max-expansions` to cap the lines expanded per start (2000 by default).
`make greedy` runs it on the Boston data.

`--algorithm astar` runs A* search (`astar.py`). From each start it expands
the line with the lowest cost so far plus `aStarHeuristic`, so the first
full line it reaches is the cheapest from that start. A step costs
`alpha * (1 - share of walking time the station saves) + km of track`; use
`--alpha` (1 by default) to weigh time saved against track length. Like
greedy, it keeps the start whose line saves the most person-hours per day.
`--max-expansions` caps the lines expanded per start (20000 by default).
`make astar ALPHA=100` runs it on the Boston data.

`--algorithm rl` runs approximate Q-learning (`qlearning.py`). Building a
line is an episode: the state is the partial line, an action is any station
the line rules allow next, and the reward is the extra time that station
saves, as a percent of all walking time. Rewards add up to the line's time
saved, so the agent maximizes the same objective as the other searches.
Q(line, station) is a weighted sum of features (demand the station newly
serves, toward the line and toward unserved tracts; segment length; turn;
how many legal next stations it leaves; stations remaining; distance from
the center), learned with epsilon-greedy Q-learning. After training, the
policy builds a line from every start (or from `--start`) by always taking
the station with the highest Q, and the line that saves the most time is
kept. It cannot back up, so a line may dead-end before `--max-stations`.
Use `--episodes` (3000 by default) and `--seed`; `--curve PATH` writes each
training episode's return to a CSV for a learning curve, and the learned
weights are printed. `make rl` runs it on the Boston data.

`make greedy-astar-report-comparison` (`src/report_comparison.py`) runs
greedy and A* over several settings and compares them:

- max stations 5, 10 and 20 (greedy and A*)
- turn limit 20°, 30° and 45° (greedy and A*)
- alpha 0, 30, 50 and 100 (A* only; greedy ignores alpha)

Settings not being varied stay at 10 stations, 30° and alpha 1. It writes
`output/greedy-astar-report/report.txt`, with a greedy section and an A*
section holding one table per sweep (hours saved per day and line length in
km), plus an SVG map of the best line at every point, such as
`astar-alpha-100.svg`. A point where no line fits the rules shows "no line".
The full run takes several minutes, mostly A* at the 45° turn limit.
Each station on a map is labeled with its neighborhood (for example "East
Boston"), and hovering over it shows its tract (for example "2. Tract 502
Suffolk (#69)"). Neighborhoods come from `data/tract_neighborhoods.csv`,
which is committed; rebuild it with `python3 scripts/build_neighborhoods.py`
if the districts change. Boston
tracts get the City of Boston's neighborhood ("Boston Neighborhood Boundaries
Approximated by 2020 Census Tracts", data.boston.gov); tracts outside Boston
get their town from the Census Bureau geocoder.

Every Boston map (from `main.py --svg` and the report) is drawn in an MBTA
style (a yellow line, white station dots, larger termini) over the water
(harbor, rivers, ponds) from `data/basemap.png`, and is titled with the
algorithm that found the line. The basemap is U.S. Census Bureau TIGER data
(2020 areal hydrography, public domain), drawn once into a fixed picture of
the 5 km Boston districts. If the districts change, the picture no longer
lines up and must be redrawn.
For the small example, pass `--tracts data/districts.csv --trips data/trips.csv`.

`make anneal-report-comparison` runs the same script for simulated annealing
only: max stations 5, 10 and 20 and turn limit 20°, 30° and 45° (no alpha
sweep, since annealing ignores alpha). It writes `output/anneal-report/`, with
`report.txt` and a map per point such as `anneal-turn-limit-45.svg`. Annealing
may keep fewer stations than the cap, so its tables add a Stations column, and
the report shows the seed used; pass another with
`make anneal-report-comparison SEED=3`. Each point is a full all-starts run, so
expect about 6-10 minutes in total, with 20 stations the slowest.

## Data pipeline

This part turns LODES commuting data into the two files the search code reads.

### Quick start

```
make setup    # install pandas and numpy
make all      # download inputs, build outputs
```

### Pipeline

| Command | What it does |
|---|---|
| `make setup` | Installs the pinned dependencies in `requirements.txt` (pandas 2.3.2, numpy 2.3.3). |
| `make fetch` | Downloads the LODES inputs into `data/raw/` with `scripts/fetch_raw.sh`. Files that already exist are skipped, and both archives are integrity-checked. |
| `make build` | Runs `scripts/parse_data.py` on `data/raw/` and writes the four outputs to `data/processed/`. Fetches the inputs first if they are missing. |
| `make test` | Runs the tests in `tests/`. |
| `make all` | `fetch`, then `build`. |
| `make clean` | Deletes the generated files in `data/processed/`. Raw inputs are kept. |

Run `make help` for the list. The Makefile accepts `PYTHON=python3.13` to choose a different interpreter.

#### Outputs (`data/processed/`)

| File | Contents |
|---|---|
| `districts.csv` | `id,name,x,y`: one row per district (census tract), ids 0..N-1. `x`, `y` are km from the south-west corner. |
| `trips.csv` | `origin_id,dest_id,trips`: average one-way home-to-work trips on a typical workday. |
| `district_lookup.csv` | Traceability: district id to tract GEOID, latitude/longitude, residents, workplaces, distance from center. |
| `build_metadata.json` | Every parameter and count used, for the report. |

`districts.csv` and `trips.csv` are the spec files the search code reads. Do not change their columns without agreeing with the search code.

Spec rules:
- Ids are whole numbers 0, 1, 2, ... with no gaps.
- `x` and `y` are km (east-west, north-south), with the origin at the south-west corner of the districts.
- `trips.csv` lists each origin-destination pair once. A to B and B to A are separate rows and are not added together.
- Pairs with zero trips may be omitted. No row has origin equal to destination.
- Every id in `trips.csv` exists in `districts.csv`. Plain numbers only: no commas in numbers, no blank cells.

#### Options

`scripts/parse_data.py` takes these flags. Pass them directly to the script; the Makefile uses the defaults.

| Flag | Default | Meaning |
|---|---|---|
| `--commutes` | (required) | LODES OD file |
| `--crosswalk` | (required) | LODES geography crosswalk |
| `--out-dir` | `data/processed` | Where to write outputs |
| `--radius-km` | `5.0` | Keep tracts within this distance of the center |
| `--center-latitude` | `42.3601` | Approximate downtown Boston |
| `--center-longitude` | `-71.0589` | Approximate downtown Boston |

The 5 km default gives 143 districts. 8 km gives 277. The radius is still an open decision.

#### Data sources

Source: U.S. Census Bureau, LEHD Origin-Destination Employment Statistics (LODES), Massachusetts, 2023, primary jobs (JT01), `main` file (Massachusetts residents working in Massachusetts).

| File | URL |
|---|---|
| `ma_od_main_JT01_2023.csv.gz` | https://lehd.ces.census.gov/data/lodes/LODES8/ma/od/ma_od_main_JT01_2023.csv.gz |
| `ma_xwalk.csv.gz` | https://lehd.ces.census.gov/data/lodes/LODES8/ma/ma_xwalk.csv.gz |
| `version.txt` | https://lehd.ces.census.gov/data/lodes/LODES8/ma/version.txt |

Citation (Census Bureau format):

> U.S. Census Bureau, "ma_od_main_JT01_2023", LEHD Origin-Destination Employment Statistics, Data Vintage 20261014_0725 (Release Format Version 8.5), https://lehd.ces.census.gov/data/lodes, accessed on {date downloaded}.

Replace `{date downloaded}` with the date you ran `make fetch`.

#### Notes on the data

- Geocodes are read as strings. They are 11 to 15 digit codes.
- A block's tract comes from the crosswalk's `trct` column (`tract_id` in the code), not the first 11 digits of the block code. 44 of 107,278 blocks disagree.
- The data uses 2020 census blocks. Any geography joined later must be the 2020 vintage.
- The raw files are gitignored (`data/raw/`). The outputs in `data/processed/` are also gitignored; run `make build` to generate them.

#### Files

```
src/main.py                command line: runs annealing, greedy, A* or RL
src/annealing.py           simulated annealing
src/greedy.py              greedy best-first search
src/astar.py               A* search
src/qlearning.py           approximate Q-learning
src/report_comparison.py   greedy, A* and annealing sweep report
src/search.py              search problem interface
src/subwayProblems.py      line rules, step cost, heuristics
src/subwayMap.py           tracts, trips, nearby tracts
src/travelTimeModel.py     the objective: average commute / person-hours saved
src/dataParser.py          reads districts.csv and trips.csv
src/line_svg.py            draws a line as an SVG map
src/state.py, src/util.py  tract State and shared helpers
output/                    generated SVG maps (gitignored)
scripts/parse_data.py      pipeline
scripts/fetch_raw.sh       downloads and verifies the LODES inputs
scripts/build_neighborhoods.py  tract -> neighborhood names (data/tract_neighborhoods.csv)
data/basemap.png           water picture under the Boston maps
Makefile                   common commands
requirements.txt           Python dependencies
tests/test_astar.py        A* tests
tests/test_report_comparison.py  sweep report tests
data/raw/                  LODES inputs (gitignored)
data/processed/            outputs (gitignored, from make build)
```

#### Tests

`make test` runs the tests in `tests/` (standard library `unittest`, no
extra packages). `tests/test_astar.py` checks A* on a small random 5 x 5 map,
against brute force over every possible line:

- A* returns the cheapest full line from each start, for alpha 0, 1 and 50.
- The line has exactly `--max-stations` stations and follows the spacing and turn rules.
- `aStarHeuristic` is admissible and consistent on every partial line.
- The expansion cap and starts with no full line return no line.
- Without `--start`, the line kept saves the most time of any start's A* line.

#### Reference results (5 km)

143 districts, 10,318 trip rows, 114,264 trips per day, 3.76% of statewide commuter flows.

| Radius | Districts | Trip rows | Trips per day | Share of statewide flows |
|---|---|---|---|---|
| 3 km | 70 | 2,738 | 42,450 | 1.40% |
| **5 km** | **143** | **10,318** | **114,264** | **3.76%** |
| 8 km | 277 | 34,902 | 281,939 | 9.27% |

Statewide totals: 2,780,041 block pairs, 3,041,932 jobs, 1,620 tracts.
