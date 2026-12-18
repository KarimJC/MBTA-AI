# Common steps for the data pipeline. Run from the repo root.
PYTHON ?= python3
RAW_DIR = data/raw
OUTPUT_DIR = data/processed
COMMUTES = $(RAW_DIR)/ma_od_main_JT01_2023.csv.gz
CROSSWALK = $(RAW_DIR)/ma_xwalk.csv.gz
PROCESSED = $(OUTPUT_DIR)/districts.csv $(OUTPUT_DIR)/trips.csv

# Search defaults (override on the command line, e.g. make anneal SEED=42)
SEED ?= 0
ALPHA ?= 1
EPISODES ?= 3000
SVG ?= output/proposed-line.svg

.PHONY: help setup fetch build test all clean anneal greedy astar rl greedy-astar-report-comparison anneal-report-comparison

help:
	@echo "make setup   install Python dependencies (requirements.txt)"
	@echo "make fetch   download LODES inputs into data/raw/ (skips existing)"
	@echo "make build   build districts/trips/lookup/metadata into data/processed/"
	@echo "make test    run the tests in tests/"
	@echo "make all     fetch, build"
	@echo "make anneal  run simulated annealing (SEED=0 SVG=output/proposed-line.svg)"
	@echo "make greedy  run greedy search (SVG=output/proposed-line.svg)"
	@echo "make astar   run A* search (ALPHA=1 SVG=output/proposed-line.svg)"
	@echo "make rl      run approximate Q-learning (SEED=0 EPISODES=3000 SVG=output/proposed-line.svg)"
	@echo "make greedy-astar-report-comparison"
	@echo "            sweep greedy and A* over stations, turn limit and alpha"
	@echo "            (writes output/greedy-astar-report/report.txt and maps)"
	@echo "make anneal-report-comparison"
	@echo "            sweep simulated annealing over stations and turn limit (SEED=0)"
	@echo "            (writes output/anneal-report/report.txt and maps)"
	@echo "make clean   delete generated files in data/processed/"

setup:
	$(PYTHON) -m pip install -r requirements.txt

fetch:
	./scripts/fetch_raw.sh

$(COMMUTES) $(CROSSWALK):
	$(MAKE) fetch

build: $(COMMUTES) $(CROSSWALK)
	$(PYTHON) scripts/parse_data.py --commutes $(COMMUTES) --crosswalk $(CROSSWALK) --out-dir $(OUTPUT_DIR)

$(PROCESSED):
	$(MAKE) build

test:
	$(PYTHON) -m unittest discover -s tests -v

all: fetch build

anneal: $(PROCESSED)
	$(PYTHON) src/main.py --seed $(SEED) --svg $(SVG)

greedy: $(PROCESSED)
	$(PYTHON) src/main.py --algorithm greedy --svg $(SVG)

astar: $(PROCESSED)
	$(PYTHON) src/main.py --algorithm astar --alpha $(ALPHA) --svg $(SVG)

rl: $(PROCESSED)
	$(PYTHON) src/main.py --algorithm rl --seed $(SEED) --episodes $(EPISODES) --svg $(SVG)

greedy-astar-report-comparison: $(PROCESSED)
	$(PYTHON) src/report_comparison.py

anneal-report-comparison: $(PROCESSED)
	$(PYTHON) src/report_comparison.py --algorithms anneal --seed $(SEED) --out-dir output/anneal-report

clean:
	rm -f $(OUTPUT_DIR)/districts.csv $(OUTPUT_DIR)/trips.csv $(OUTPUT_DIR)/district_lookup.csv $(OUTPUT_DIR)/build_metadata.json
