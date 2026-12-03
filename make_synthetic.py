#!/usr/bin/env python
"""Create a tiny WANDS-format dataset for smoke tests (never report metrics from it).

    python make_synthetic.py --out-dir /tmp/wands_synth
"""
import argparse

from wandsrank.synthetic import make_synthetic

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/synthetic")
    a = ap.parse_args()
    print("wrote", make_synthetic(a.out_dir))
