import argparse
import gzip
import os
import time
from urllib import request

import pandas as pd

from pipeline import ReservoirSample, TriestBase, TriestIMPR

URL = "https://snap.stanford.edu/data/web-Stanford.txt.gz"
LOCAL_PATH = "web-Stanford.txt.gz"


def get_real_dataset():
    """Downloads and reads the Web Stanford directly from SNAP."""
    print("Downloading Web Stanford...")

    if not os.path.exists(LOCAL_PATH):
        request.urlretrieve(URL, LOCAL_PATH)


def stream_dataset():
    dedup = set()
    with gzip.open(LOCAL_PATH, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue

            vertices = line.split("\t")
            u, v = int(vertices[0]), int(vertices[1])

            if u == v:
                continue

            edge = (min(u, v), max(u, v))

            if edge in dedup:
                continue

            dedup.add(edge)

            yield edge


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate TRIÈST-BASE and TRIÈST-IMPR on a graph dataset."
    )
    parser.add_argument(
        "-M",
        type=int,
        default=200000,
        help="Sample size(s) M (default: 200000)",
    )
    return parser.parse_args()


def count_triangle(M):
    tb = TriestBase(M)
    ti = TriestIMPR(M)

    start_time = time.time()
    print("Count triangle using Triest Base")
    tb.execute(stream_dataset())
    print("Approximate number of triangle", f"{tb.get_estimate_global_counter():.2f}")
    print("Elapsed time:", f"{time.time() - start_time:.2f} seconds")

    start_time = time.time()
    print("Count triangle using Triest Improved")
    ti.execute(stream_dataset())
    print("Approximate number of triangle", f"{ti.get_estimate_global_counter():.2f}")
    print("Elapsed time:", f"{time.time() - start_time:.2f} seconds")


if __name__ == "__main__":
    args = parse_args()
    get_real_dataset()

    count_triangle(args.M)
