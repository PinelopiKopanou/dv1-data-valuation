# Σταθεροί τυχαίοι σπόροι (3 seeds για Spearman rank correlation)
SEEDS = [42, 123, 999]

# Επαναλήψεις για στατιστικά έγκυρες μετρήσεις χρόνου
TIMING_RUNS = 5
WARMUP_RUNS = 1

# 3 Datasets: 2 tabular + 1 pre-computed embeddings (χωρίς GPU)
DATASETS = [
    "electricity",
    "2dplanes",
    "cifar10-embeddings",
]

# Μεγέθη training set
N_SAMPLING = [500, 2000]          # Για TMC-Shapley (και LOO, KNN-Shapley)
N_CHEAP_ONLY = [10000]            # Επιπλέον μόνο για LOO και KNN-Shapley

# Σταθερά μεγέθη validation και test sets
VALID_COUNT = 500
TEST_COUNT = 1000

# Ποσοστά θορύβου ετικετών (label noise)
NOISE_RATES = [0.05, 0.10, 0.20]

# Παράμετροι TMC-Shapley
TMC_PERMUTATIONS = 200
TMC_CONVERGENCE_CHECKPOINTS = [20, 40, 60, 80, 100, 120, 150, 200]

# Μείωση διαστάσεων για τα embeddings (2048 -> 64), fit μόνο στο train set
PCA_DIM = 64

# --- Budget πειραμάτων ---

# Μεταθέσεις TMC-Shapley ανά (dataset, n)
TMC_PERMS = {
    ("electricity", 500): 200,
    ("electricity", 2000): 50,
    ("2dplanes", 500): 200,
    ("2dplanes", 2000): 50,
    ("cifar10-embeddings", 500): 100,
    ("cifar10-embeddings", 2000): 50,
}

# 1 dataset για την καμπύλη σύγκλισης TMC (200 μεταθέσεις)
CONVERGENCE_SPEC = {
    "dataset": "electricity",
    "train_count": 2000,
    "noise_rate": 0.10,
    "tmc_perms": 200,
}

# Παράλληλα processes για τα 3 seeds (1 thread το καθένα)
MAX_WORKERS = 3


def get_tmc_perms(dataset: str, n: int, noise_rate: float) -> int:
    if (
        dataset == CONVERGENCE_SPEC["dataset"]
        and n == CONVERGENCE_SPEC["train_count"]
        and noise_rate == CONVERGENCE_SPEC["noise_rate"]
    ):
        return CONVERGENCE_SPEC["tmc_perms"]
    return TMC_PERMS[(dataset, n)]


def get_timing_runs(method: str, dataset: str, n: int) -> int:
    """5 runs στα γρήγορα, 3 (=τα 3 seeds) στα βαριά TMC, 1 στα βαριά ντετερμινιστικά LOO."""
    if method == "knn_shapley":
        return TIMING_RUNS
    if method == "loo":
        if n == 500 or (n == 2000 and dataset != "cifar10-embeddings"):
            return TIMING_RUNS
        return 1
    if method == "tmc_shapley":
        if n == 500 and dataset != "cifar10-embeddings":
            return TIMING_RUNS
        return 3
    raise ValueError(f"Unknown method: {method}")