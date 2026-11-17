#!/usr/bin/env bash
# Download the LODES inputs into data/raw/ (skips files that already exist).
set -euo pipefail

RAW_DIR="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
BASE="https://lehd.ces.census.gov/data/lodes/LODES8/ma"
mkdir -p "$RAW_DIR"

fetch() {
  local name="$1" url="$2"
  local dest="$RAW_DIR/$name"
  if [ -s "$dest" ]; then
    echo "exists, skipping: $name"
    return
  fi
  echo "downloading: $name"
  curl -fL --retry 3 -o "$dest.part" "$url"
  mv "$dest.part" "$dest"
}

fetch ma_od_main_JT01_2023.csv.gz "$BASE/od/ma_od_main_JT01_2023.csv.gz"
fetch ma_xwalk.csv.gz "$BASE/ma_xwalk.csv.gz"
fetch version.txt "$BASE/version.txt"

# Confirm the archives are intact before anything reads them.
gzip -t "$RAW_DIR/ma_od_main_JT01_2023.csv.gz"
gzip -t "$RAW_DIR/ma_xwalk.csv.gz"
echo "raw inputs ready in $RAW_DIR"
