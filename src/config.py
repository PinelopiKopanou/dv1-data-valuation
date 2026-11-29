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
