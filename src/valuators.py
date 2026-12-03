import contextlib
import threading
import time
import numpy as np
import psutil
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


class _PeakRSSSampler:
    """Μέγιστη μνήμη (RSS) της διεργασίας, με δειγματοληψία κάθε 10 ms σε νήμα παρασκηνίου."""

    def __init__(self, interval: float = 0.01):
        self.interval = interval
        self._proc = psutil.Process()
        self._stop = threading.Event()
        self.baseline = 0
        self.peak = 0

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._proc.memory_info().rss)
            self._stop.wait(self.interval)

    def __enter__(self):
        self.baseline = self._proc.memory_info().rss
        self.peak = self.baseline
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self._proc.memory_info().rss)        


def run_valuation(
    method: str,
    fetcher,
    seed: int = 42,
    k_neighbors: int = 10,
    tmc_perms: int = 200,
    tmc_gr_threshold: float = 0.0,
    return_perm_history: bool = False,
    measure_memory: bool = False,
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

    # Μνήμη ΜΟΝΟ όταν ζητηθεί (π.χ. στο warm-up run), ώστε να μην επηρεάζει τον χρόνο
    mem = _PeakRSSSampler() if measure_memory else contextlib.nullcontext()
    with mem, _FitCounter() as fit_counter:
        t0 = time.perf_counter()
        dv.train(**train_kwargs)
        elapsed = time.perf_counter() - t0

    if method == "tmc_shapley":
        # Κλασικός TMC-Shapley estimator (μέσος όρος ανά μετάθεση, Ghorbani & Zou 2019),
        # ίδιος με τα checkpoints της καμπύλης σύγκλισης perm_history[:k].mean(axis=0)
        perm_hist = np.asarray(
            dv.sampler.marginal_increment_array_stack, dtype=np.float64
        )
        data_values = perm_hist.mean(axis=0).reshape(-1)
    else:
        perm_hist = None
        data_values = np.asarray(dv.data_values, dtype=np.float64).reshape(-1)

    result = {
        "method": method,
        "seed": seed,
        "data_values": data_values,
        "wall_time_sec": float(elapsed),
        "peak_rss_mb": float(mem.peak / 2**20) if measure_memory else None,
        "peak_delta_mb": float((mem.peak - mem.baseline) / 2**20) if measure_memory else None,
        "utility_evals": int(fit_counter.count),
    }

    if return_perm_history and perm_hist is not None:
        result["perm_history"] = perm_hist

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
                measure_memory=True,                
            )
            nl = noisy_label_metrics(res["data_values"], fetcher.noisy_train_indices)
            extra = f" | perm_history={res['perm_history'].shape}" if "perm_history" in res else ""
            print(
                f"  [OK] {m:12s} | time={res['wall_time_sec']:.3f}s | "
                f"mem=+{res['peak_delta_mb']:.1f}MB | evals={res['utility_evals']} | "                f"F1={nl['f1']:.3f}{extra}"
            )
