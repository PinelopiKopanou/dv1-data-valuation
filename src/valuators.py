import time
import tracemalloc
import numpy as np
from opendataval.dataval import DataShapley, KNNShapley, LeaveOneOut
from opendataval.dataval.margcontrib import GrTMCSampler
from opendataval.model import ModelFactory
from opendataval.model.api import ClassifierSkLearnWrapper


class _FitCounter:
    """Μετράει ακριβώς πόσες φορές καλείται η fit() της Logistic Regression (utility evaluations)."""

    def __init__(self):
        self.count = 0
        self._orig_fit = None

    def __enter__(self):
        self._orig_fit = ClassifierSkLearnWrapper.fit
        counter = self

        def _counted_fit(model_self, *args, **kwargs):
            counter.count += 1
            return counter._orig_fit(model_self, *args, **kwargs)

        ClassifierSkLearnWrapper.fit = _counted_fit
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        ClassifierSkLearnWrapper.fit = self._orig_fit


class _SafeTMCSampler(GrTMCSampler):
    """Αποτρέπει ZeroDivisionError στο Gelman-Rubin όταν τα permutations είναι < 20."""

    def _compute_gr_statistic(self, samples: np.ndarray) -> float:
        if len(samples) < 20:
            return self.GR_MAX
        return super()._compute_gr_statistic(samples)


def run_valuation(
    method: str,
    fetcher,
    seed: int = 42,
    k_neighbors: int = 10,
    tmc_perms: int = 200,
    tmc_gr_threshold: float = 0.0,
    return_perm_history: bool = False,
) -> dict:
    """
    Εκτελεί μία από τις 3 μεθόδους DV1 ('loo', 'knn_shapley', 'tmc_shapley')
    και επιστρέφει data_values, wall_time_sec, peak_memory_mb και utility_evals.
    """
    rng = np.random.RandomState(seed)

    if method == "loo":
        pred_model = ModelFactory("sklogreg", fetcher=fetcher, device="cpu")
        dv = LeaveOneOut(random_state=rng)
        train_kwargs = {"fetcher": fetcher, "pred_model": pred_model}
    elif method == "knn_shapley":
        dv = KNNShapley(k_neighbors=k_neighbors, random_state=rng)
        train_kwargs = {"fetcher": fetcher}
    elif method == "tmc_shapley":
        pred_model = ModelFactory("sklogreg", fetcher=fetcher, device="cpu")
        sampler = _SafeTMCSampler(
            gr_threshold=tmc_gr_threshold,
            max_mc_epochs=1,
            models_per_epoch=tmc_perms,
            min_models=tmc_perms,
            cache_name=None,
            random_state=rng,
        )
        dv = DataShapley(sampler=sampler)
        train_kwargs = {"fetcher": fetcher, "pred_model": pred_model}
    else:
        raise ValueError(f"Άγνωστη μέθοδος: {method}")

    tracemalloc.start()
    t0 = time.perf_counter()
    with _FitCounter() as fit_counter:
        dv.train(**train_kwargs)
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    result = {
        "method": method,
        "seed": seed,
        "data_values": np.asarray(dv.data_values, dtype=np.float64).reshape(-1),
        "wall_time_sec": float(elapsed),
        "peak_memory_mb": float(peak_bytes / (1024 * 1024)),
        "utility_evals": int(fit_counter.count),
    }

    if return_perm_history and method == "tmc_shapley":
        result["perm_history"] = np.asarray(
            dv.sampler.marginal_increment_array_stack, dtype=np.float64
        )

    return result


if __name__ == "__main__":
    from src.data import load_dataset
    from src.metrics import noisy_label_metrics

    print("=== Smoke Test: src/valuators.py (N=100, noise=10%) ===")
    for ds in ("electricity", "cifar10-embeddings"):
        fetcher = load_dataset(ds, train_count=100, noise_rate=0.10)
        print(f"\nDataset: {ds}")
        for m in ("loo", "knn_shapley", "tmc_shapley"):
            res = run_valuation(
                m,
                fetcher,
                seed=42,
                tmc_perms=5 if ds == "electricity" else 2,
                return_perm_history=(m == "tmc_shapley"),
            )
            nl = noisy_label_metrics(res["data_values"], fetcher.noisy_train_indices)
            extra = f" | perm_history={res['perm_history'].shape}" if "perm_history" in res else ""
            print(
                f"  [OK] {m:12s} | time={res['wall_time_sec']:.3f}s | "
                f"mem={res['peak_memory_mb']:.2f}MB | evals={res['utility_evals']} | "
                f"F1={nl['f1']:.3f}{extra}"
            )
