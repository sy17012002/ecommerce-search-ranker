#!/usr/bin/env bash
# Download Wayfair's WANDS dataset into data/wands/ (3 tab-separated .csv files, ~95 MB).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/wands
tmp="$(mktemp -d)"
git clone --depth 1 https://github.com/wayfair/WANDS.git "$tmp/WANDS"
cp "$tmp/WANDS/dataset/"{product,query,label}.csv data/wands/
rm -rf "$tmp"
wc -l data/wands/*.csv
echo "Done. Check the WANDS repo for the dataset license terms before redistributing."
