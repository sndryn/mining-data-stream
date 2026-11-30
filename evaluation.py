"""
evaluation.py

Evaluates both `TriestBase` (from `triest_base.py`) and `TriestImproved`
(from `triest_improved.py`) on a graph dataset (defaulting to `web-Stanford.txt`),
comparing global triangle estimates, relative error, and runtime across M and seeds.
"""

import argparse
from pathlib import Path
import time
from typing import List

from triest_base import TriestBase, stream_edges_from_file
from triest_improved import TriestImproved

from urllib.request import urlretrieve
from urllib.parse import urlparse
import os


DEFAULT_DATASET_URL = "https://snap.stanford.edu/data/web-Stanford.txt.gz"
DEFAULT_M = 20000
DEFAULT_SEED = 42
SNAP_WEB_STANFORD_TRIANGLES = 11_329_473

def download_dataset(url):
    dataset_path = Path(Path(urlparse(url).path).name)
    urlretrieve(url, dataset_path)

    return dataset_path

def evaluate_dataset(
    dataset_path: Path,
    sample_sizes: List[int],
    seeds: List[int],
    reference_triangles: float,
) -> None:
    """Run TRIÈST-BASE and TRIÈST-IMPR across given sample sizes M and seeds."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    print(f"Dataset: {dataset_path}")
    print(f"Reference triangles: {reference_triangles:,.0f}\n")
    print(
        f"{'Algorithm':<10} | {'M':>8} | {'Seed':>5} | {'Edges (t)':>9} | "
        f"{'Est. Triangles':>15} | {'Rel. Error':>10} | {'Time (s)':>8}"
    )
    print("-" * 82)

    algorithms = [
        ("BASE", TriestBase),
        ("IMPROVED", TriestImproved),
    ]

    for m in sample_sizes:
        for seed in seeds:
            for alg_name, alg_cls in algorithms:
                model = alg_cls(max_sample_edges=m, seed=seed)
                edge_stream = stream_edges_from_file(dataset_path)

                t0 = time.perf_counter()
                model.run_stream(edge_stream)
                elapsed = time.perf_counter() - t0

                est = model.global_triangle_estimate()
                rel_error = (
                    abs(est - reference_triangles) / reference_triangles
                    if reference_triangles > 0
                    else 0.0
                )

                print(
                    f"{alg_name:<10} | {m:>8d} | {seed:>5d} | {model.t:>9d} | "
                    f"{est:>15,.1f} | {rel_error:>9.2%} | {elapsed:>8.3f}"
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate TRIÈST-BASE and TRIÈST-IMPR on a graph dataset."
    )
    parser.add_argument(
        "--dataset-url",
        dest="dataset_url",
        type=str,
        default=DEFAULT_DATASET_URL,
        help=f"URL path to the edge-list dataset file (default: {DEFAULT_DATASET_URL})",
    )
    parser.add_argument(
        "--m",
        "--m-values",
        dest="m_values",
        type=int,
        nargs="+",
        default=[DEFAULT_M],
        help=f"Sample size(s) M (default: {DEFAULT_M})",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[DEFAULT_SEED],
        help=f"Random seed(s) for reproducibility (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--reference",
        type=float,
        default=float(SNAP_WEB_STANFORD_TRIANGLES),
        help=f"Reference global triangle count (default: {SNAP_WEB_STANFORD_TRIANGLES})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    dataset_path = download_dataset(args.dataset_url)
    evaluate_dataset(
        dataset_path=dataset_path,
        sample_sizes=args.m_values,
        seeds=args.seeds,
        reference_triangles=args.reference,
    )