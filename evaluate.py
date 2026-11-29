import gzip
import os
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


if __name__ == "__main__":
    get_real_dataset()

    a = TriestIMPR(200000)
    a.execute(stream_dataset())
    print("M penuh:", a.get_estimate_global_counter())

