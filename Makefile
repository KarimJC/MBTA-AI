# Common steps for the data pipeline. Run from the repo root.
PYTHON ?= python3
RAW_DIR = data/raw
OUTPUT_DIR = data/processed
COMMUTES = $(RAW_DIR)/ma_od_main_JT01_2023.csv.gz
CROSSWALK = $(RAW_DIR)/ma_xwalk.csv.gz

.PHONY: help setup fetch build test all clean

help:
	@echo "make setup   install Python dependencies (requirements.txt)"
	@echo "make fetch   download LODES inputs into data/raw/ (skips existing)"
	@echo "make build   build districts/trips/lookup/metadata into data/processed/"
	@echo "make test    run the test suite"
	@echo "make all     fetch, build, test"
	@echo "make clean   delete generated files in data/processed/"

setup:
	$(PYTHON) -m pip install -r requirements.txt

fetch:
	./scripts/fetch_raw.sh

$(COMMUTES) $(CROSSWALK):
	$(MAKE) fetch

build: $(COMMUTES) $(CROSSWALK)
	$(PYTHON) scripts/parse_data.py --commutes $(COMMUTES) --crosswalk $(CROSSWALK) --out-dir $(OUTPUT_DIR)

test:
	$(PYTHON) -m unittest discover -s tests -v

all: fetch build test

clean:
	rm -f $(OUTPUT_DIR)/districts.csv $(OUTPUT_DIR)/trips.csv $(OUTPUT_DIR)/district_lookup.csv $(OUTPUT_DIR)/build_metadata.json
