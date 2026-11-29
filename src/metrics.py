import itertools
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import torch


def to_numpy_xy(x, y):
    """Μετατρέπει features (ndarray, Tensor ή PyTorch Subset) και one-hot labels σε numpy arrays."""
    if isinstance(x, torch.Tensor):
        x_np = x.detach().cpu().numpy()
    elif isinstance(x, np.ndarray):
        x_np = x
    else:
        # PyTorch Subset / Dataset
        rows = []
        for i in range(len(x)):
            item = x[i]
            if isinstance(item, torch.Tensor):
                item = item.detach().cpu().numpy()
            rows.append(np.asarray(item))
        x_np = np.stack(rows, axis=0)

    if isinstance(y, torch.Tensor):
        y_np = y.detach().cpu().numpy()
    else:
        y_np = np.asarray(y)

    if y_np.ndim == 2 and y_np.shape[1] > 1:
        y_np = np.argmax(y_np, axis=1)
    else:
        y_np = y_np.reshape(-1)

    return x_np.astype(np.float32, copy=False), y_np


def noisy_label_metrics(data_values: np.ndarray, noisy_indices: np.ndarray) -> dict:
    """
    Εντοπισμός θορυβωδών ετικετών: επιλέγει τα k σημεία με τη χαμηλότερη τιμή
    (όπου k = πλήθος πραγματικά αλλοιωμένων σημείων) και επιστρέφει Precision, Recall, F1.
    """
    values = np.asarray(data_values, dtype=np.float64).reshape(-1)
    noisy_set = set(np.asarray(noisy_indices, dtype=int).tolist())
    k = len(noisy_set)

    if k == 0:
        return {"k": 0, "tp": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    flagged = set(np.argsort(values, kind="mergesort")[:k].tolist())
    tp = len(flagged & noisy_set)
    precision = tp / len(flagged)
    recall = tp / k
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "k": k,
        "tp": tp,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def point_removal_curve(
    data_values: np.ndarray,
    x_train,
    y_train,
    x_test,
    y_test,
    fractions=(0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50),
    random_state: int = 42,
) -> dict:
    """
    Αφαιρεί σημεία σε φθίνουσα (high_to_low) και αύξουσα (low_to_high) σειρά αξίας,
    επανεκπαιδεύει LogisticRegression και επιστρέφει την ακρίβεια στο test set.
    """
    x_tr, y_tr = to_numpy_xy(x_train, y_train)
    x_te, y_te = to_numpy_xy(x_test, y_test)
    values = np.asarray(data_values, dtype=np.float64).reshape(-1)
    n = len(values)

    order_low_to_high = np.argsort(values, kind="mergesort")
    order_high_to_low = order_low_to_high[::-1]

    def _eval_order(remove_order):
        accs = []
        for frac in fractions:
            n_remove = int(round(frac * n))
            keep_idx = remove_order[n_remove:]
            if len(keep_idx) == 0:
                accs.append(float("nan"))
                continue
            y_keep = y_tr[keep_idx]
            unique_classes = np.unique(y_keep)
            if len(unique_classes) < 2:
                # Fallback αν μείνει μόνο 1 κλάση
                pred = np.full_like(y_te, unique_classes[0])
                accs.append(float(accuracy_score(y_te, pred)))
                continue
            clf = LogisticRegression(max_iter=1000, random_state=random_state)
            clf.fit(x_tr[keep_idx], y_keep)
            accs.append(float(accuracy_score(y_te, clf.predict(x_te))))
        return accs

    return {
        "fractions": [float(f) for f in fractions],
        "high_to_low": _eval_order(order_high_to_low),
        "low_to_high": _eval_order(order_low_to_high),
    }


def spearman_stability(values_per_seed: list[np.ndarray]) -> dict:
    """Υπολογίζει pairwise Spearman rank correlation μεταξύ εκτελέσεων (π.χ. 3 seeds)."""
    corrs = []
    for a, b in itertools.combinations(values_per_seed, 2):
        a = np.asarray(a, dtype=np.float64).reshape(-1)
        b = np.asarray(b, dtype=np.float64).reshape(-1)
        if np.allclose(a, a[0]) and np.allclose(b, b[0]):
            rho = 1.0
        else:
            rho = float(stats.spearmanr(a, b).statistic)
        corrs.append(rho)

    valid = [c for c in corrs if not np.isnan(c)]
    return {
        "pairwise": corrs,
        "mean": float(np.mean(valid)) if valid else float("nan"),
        "std": float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
    }


def summarize_timings(times: list[float]) -> dict:
    """Υπολογίζει mean, median, std και 95% CI για >=5 μετρήσεις χρόνου."""
    arr = np.asarray(times, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    median = float(np.median(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci95 = t_crit * std / np.sqrt(n)
    else:
        ci95 = 0.0
    return {
        "n_runs": n,
        "mean": mean,
        "median": median,
        "std": std,
        "ci95": float(ci95),
    }


if __name__ == "__main__":
    from opendataval.dataval import KNNShapley
    from src.data import load_dataset

    print("=== Smoke Test: src/metrics.py (electricity & cifar10-embeddings, N=500, noise=10%) ===")
    for ds in ("electricity", "cifar10-embeddings"):
        fetcher = load_dataset(ds, train_count=500, noise_rate=0.10)
        x_tr, y_tr, x_va, y_va, x_te, y_te = fetcher.datapoints

        # KNNShapley με 3 seeds (μόνο για έλεγχο μετρικών)
        vals_seeds = []
        for seed in (42, 123, 999):
            dv = KNNShapley(k_neighbors=10, random_state=seed)
            dv.train(fetcher=fetcher)
            vals_seeds.append(dv.data_values)

        nl = noisy_label_metrics(vals_seeds[0], fetcher.noisy_train_indices)
        pr = point_removal_curve(
            vals_seeds[0], x_tr, y_tr, x_te, y_te, fractions=(0.0, 0.10, 0.20, 0.50)
        )
        sp = spearman_stability(vals_seeds)

        print(f"\n[OK] {ds}:")
        print(f"  Noisy Label Detection: P={nl['precision']:.3f}, R={nl['recall']:.3f}, F1={nl['f1']:.3f} (TP={nl['tp']}/{nl['k']})")
        print(f"  Point Removal (0%,10%,20%,50%) high->low: {[round(a, 3) for a in pr['high_to_low']]}")
        print(f"  Point Removal (0%,10%,20%,50%) low->high: {[round(a, 3) for a in pr['low_to_high']]}")
        print(f"  Spearman Stability (3 seeds): mean={sp['mean']:.4f}, std={sp['std']:.4f}")
