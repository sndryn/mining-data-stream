PYTHON ?= python3
DATASET_DEFAULT_URL ?= https://snap.stanford.edu/data/web-Stanford.txt.gz
DEFAULT_M ?= 20000
SEEDS ?= 1 2 3
EXP_M_VALUES ?= 10000 25000 50000 100000 200000
DATASET_SMALL_GRAPH_URL ?= https://stream-web-stanford.s3.eu-north-1.amazonaws.com/small_graph.txt

.PHONY: all run exp check clean

# Default target: runs the full comparison experiment (BASE vs IMPROVED)
all: exp

# Single quick run using default parameters (M=20000, seed=42)
# Example override: make run DEFAULT_M=50000 DATASET=https://snap.stanford.edu/data/web-Stanford.txt.gz
run:
	$(PYTHON) evaluation.py --dataset-url $(DATASET_DEFAULT_URL) --m $(DEFAULT_M)

# Full experiment run across multiple sample sizes M and seeds for the report
exp:
	$(PYTHON) evaluation.py --dataset-url $(DATASET_DEFAULT_URL) --m $(EXP_M_VALUES) --seeds $(SEEDS)

# Quick syntax/import check for all modules
check:
	$(PYTHON) -m py_compile triest_base.py triest_improved.py evaluation.py

# Remove temporary Python cache files
clean:
	rm -rf __pycache__ .pytest_cache

run-small:
	$(PYTHON) evaluation.py --dataset-url $(DATASET_SMALL_GRAPH_URL) --m 20 --seeds $(SEEDS) --reference 12
