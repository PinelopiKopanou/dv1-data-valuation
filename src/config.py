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

# 1 config για την καμπύλη σύγκλισης TMC (τιμές & F1 ανά checkpoint μεταθέσεων)
CONVERGENCE_SPEC = {
    "dataset": "electricity",
    "train_count": 2000,
    "noise_rate": 0.10,
}

# Παράλληλα processes για τα 3 seeds (1 thread το καθένα)
MAX_WORKERS = 3


def get_tmc_perms(dataset: str, n: int, noise_rate: float) -> int:
    """Ίδιος αριθμός μεταθέσεων σε όλα τα configs."""
    return TMC_PERMUTATIONS


def is_heavy(method: str, dataset: str, n: int) -> bool:
    """Βαριά configs: χωρίς warm-up run· τη μνήμη τη μετρά το 1ο timing run."""
    if method == "loo":
        return n == 10000 or (n == 2000 and dataset == "cifar10-embeddings")
    if method == "tmc_shapley":
        return n == 2000 or (n == 500 and dataset == "cifar10-embeddings")
    return False