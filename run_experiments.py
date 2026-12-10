import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import torch

torch.set_num_threads(1)

from src.config import (
    CONVERGENCE_SPEC,
    DATASETS,
    MAX_WORKERS,
    N_CHEAP_ONLY,
    N_SAMPLING,
    NOISE_RATES,
    SEEDS,
    TMC_CONVERGENCE_CHECKPOINTS,
    TIMING_RUNS,
    get_tmc_perms,
    is_heavy,
)
from src.data import load_dataset
from src.metrics import (
    noisy_label_metrics,
    point_removal_curve,
    spearman_stability,
    summarize_timings,
)
from src.valuators import run_valuation


def _run_single_worker(args):
    """Εκτελεί 1 valuation run σε καθαρή διεργασία και αποθηκεύει τα αποτελέσματα."""
    warnings.filterwarnings("ignore")
    fetcher = load_dataset(args.dataset, train_count=args.n, noise_rate=args.noise)
    res = run_valuation(
        method=args.method,
        fetcher=fetcher,
        seed=args.seed,
        tmc_perms=args.tmc_perms,
        return_perm_history=args.return_perm_history,
        measure_memory=args.measure_memory,
    )

    npz_payload = {"data_values": res["data_values"]}
    if "perm_history" in res:
        npz_payload["perm_history"] = res["perm_history"]
    np.savez_compressed(args.out_npz, **npz_payload)

    meta = {
        "method": res["method"],
        "seed": res["seed"],
        "wall_time_sec": res["wall_time_sec"],
        "peak_rss_mb": res["peak_rss_mb"],
        "peak_delta_mb": res["peak_delta_mb"],
        "utility_evals": res["utility_evals"],
    }
    Path(args.out_json).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _spawn_worker(
    dataset: str,
    n: int,
    noise: float,
    method: str,
    seed: int,
    tmc_perms: int,
    measure_memory: bool,
    return_perm_history: bool,
    tmp_dir: Path,
    tag: str,
) -> dict:
    """Καλεί το run_experiments.py --worker σε ξεχωριστό subprocess (1 thread)."""
    out_json = tmp_dir / f"{tag}.json"
    out_npz = tmp_dir / f"{tag}.npz"
    cmd = [
        sys.executable,
        __file__,
        "--worker",
        "--dataset",
        dataset,
        "--n",
        str(n),
        "--noise",
        str(noise),
        "--method",
        method,
        "--seed",
        str(seed),
        "--tmc-perms",
        str(tmc_perms),
        "--out-json",
        str(out_json),
        "--out-npz",
        str(out_npz),
    ]
    if measure_memory:
        cmd.append("--measure-memory")
    if return_perm_history:
        cmd.append("--return-perm-history")

    env = os.environ.copy()
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[var] = "1"

    subprocess.run(cmd, check=True, env=env)
    meta = json.loads(out_json.read_text(encoding="utf-8"))
    with np.load(out_npz) as data:
        meta["data_values"] = data["data_values"]
        if "perm_history" in data:
            meta["perm_history"] = data["perm_history"]
    out_json.unlink(missing_ok=True)
    out_npz.unlink(missing_ok=True)
    return meta


def _compute_convergence(
    perm_histories: list[np.ndarray],
    seeds: list[int],
    noisy_indices: np.ndarray,
    checkpoints: list[int],
) -> dict:
    """Υπολογίζει σύγκλιση τιμών και noisy-label F1 ανά checkpoint μεταθέσεων."""
    max_k = perm_histories[0].shape[0]
    valid_cps = [k for k in checkpoints if k <= max_k]
    if max_k not in valid_cps:
        valid_cps.append(max_k)

    per_seed = {}
    for seed, hist in zip(seeds, perm_histories):
        final_vals = hist.mean(axis=0)
        final_norm = float(np.linalg.norm(final_vals)) or 1.0
        rows = []
        for k in valid_cps:
            vals_k = hist[:k].mean(axis=0)
            nl = noisy_label_metrics(vals_k, noisy_indices)
            rel_l2 = float(np.linalg.norm(vals_k - final_vals) / final_norm)
            rho = spearman_stability([vals_k, final_vals])["mean"]
            rows.append(
                {
                    "permutations": int(k),
                    "precision": nl["precision"],
                    "recall": nl["recall"],
                    "f1": nl["f1"],
                    "rel_l2_to_final": rel_l2,
                    "spearman_to_final": rho,
                }
            )
        per_seed[str(seed)] = rows

    agg = []
    for idx, k in enumerate(valid_cps):
        f1s = [per_seed[str(s)][idx]["f1"] for s in seeds]
        l2s = [per_seed[str(s)][idx]["rel_l2_to_final"] for s in seeds]
        rhos = [per_seed[str(s)][idx]["spearman_to_final"] for s in seeds]
        agg.append(
            {
                "permutations": int(k),
                "f1_mean": float(np.mean(f1s)),
                "f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
                "rel_l2_mean": float(np.mean(l2s)),
                "spearman_mean": float(np.mean(rhos)),
            }
        )
    return {"checkpoints": valid_cps, "per_seed": per_seed, "aggregated": agg}


def _extend_timing(
    record: dict, stem: str, n_timing: int, tmp_dir: Path, out_npz: Path
) -> dict:
    """Συμπληρώνει τα timing runs που λείπουν σε υπάρχον αποτέλεσμα με ίδιες ρυθμίσεις."""
    seeds = record["seeds"]
    new_idx = list(range(record["timing"]["n_runs"], n_timing))
    by_idx = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {}
        for i in new_idx:
            s = seeds[i % len(seeds)]
            fut = pool.submit(
                _spawn_worker,
                record["dataset"],
                record["n"],
                record["noise_rate"],
                record["method"],
                seed=s,
                tmc_perms=record["tmc_perms"],
                measure_memory=False,
                return_perm_history=False,
                tmp_dir=tmp_dir,
                tag=f"{stem}_r{i}_s{s}",
            )
            futures[fut] = i
        for fut in as_completed(futures):
            by_idx[futures[fut]] = fut.result()
    new = [by_idx[i] for i in new_idx]

    # Ίδιο seed -> ίδιες τιμές: τα νέα runs μετρούν ακριβώς τον ίδιο υπολογισμό
    with np.load(out_npz) as saved:
        for r in new:
            if not np.allclose(r["data_values"], saved[f"values_seed_{r['seed']}"]):
                raise RuntimeError(f"{stem}: διαφορετικές τιμές για seed {r['seed']}")

    times = record["timing"]["raw_sec"] + [r["wall_time_sec"] for r in new]
    evals = record["utility_evals"]["raw"] + [r["utility_evals"] for r in new]
    record["timing"] = {**summarize_timings(times), "raw_sec": times}
    record["utility_evals"] = {
        "raw": evals,
        "mean": float(np.mean(evals)),
        "median": float(np.median(evals)),
    }
    return record


def _aggregate_all(runs_dir: Path, results_dir: Path):
    """Συγκεντρώνει όλα τα ολοκληρωμένα runs σε summary.json και summary.csv."""
    records = []
    for p in sorted(runs_dir.glob("*.json")):
        records.append(json.loads(p.read_text(encoding="utf-8")))

    (results_dir / "summary.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )

    csv_path = results_dir / "summary.csv"
    fields = [
        "dataset",
        "n",
        "noise_rate",
        "method",
        "tmc_perms",
        "n_seeds",
        "f1_mean",
        "f1_std",
        "precision_mean",
        "recall_mean",
        "spearman_mean",
        "spearman_std",
        "time_median_sec",
        "time_mean_sec",
        "time_std_sec",
        "time_ci95_sec",
        "n_timing_runs",
        "peak_rss_mb",
        "peak_delta_mb",
        "utility_evals_mean",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "dataset": r["dataset"],
                    "n": r["n"],
                    "noise_rate": r["noise_rate"],
                    "method": r["method"],
                    "tmc_perms": r["tmc_perms"],
                    "n_seeds": len(r["seeds"]),
                    "f1_mean": round(r["noisy_label"]["f1_mean"], 4),
                    "f1_std": round(r["noisy_label"]["f1_std"], 4),
                    "precision_mean": round(r["noisy_label"]["precision_mean"], 4),
                    "recall_mean": round(r["noisy_label"]["recall_mean"], 4),
                    "spearman_mean": round(r["spearman"]["mean"], 4),
                    "spearman_std": round(r["spearman"]["std"], 4),
                    "time_median_sec": round(r["timing"]["median"], 4),
                    "time_mean_sec": round(r["timing"]["mean"], 4),
                    "time_std_sec": round(r["timing"]["std"], 4),
                    "time_ci95_sec": round(r["timing"]["ci95"], 4),
                    "n_timing_runs": r["timing"]["n_runs"],
                    "peak_rss_mb": round(r["memory"]["peak_rss_mb"], 2),
                    "peak_delta_mb": round(r["memory"]["peak_delta_mb"], 2),
                    "utility_evals_mean": round(r["utility_evals"]["mean"], 1),
                }
            )


def run_all(smoke: bool = False, force: bool = False):
    warnings.filterwarnings("ignore")
    results_dir = Path("results")
    runs_dir = results_dir / ("smoke_runs" if smoke else "runs")
    tmp_dir = results_dir / "_tmp"
    runs_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    datasets = ["electricity", "cifar10-embeddings"] if smoke else DATASETS
    sizes = [100] if smoke else (N_SAMPLING + N_CHEAP_ONLY)
    noises = [0.10] if smoke else NOISE_RATES
    seeds = [42, 123] if smoke else SEEDS

    combos = []
    for ds in datasets:
        for n in sizes:
            methods = (
                ["knn_shapley", "loo", "tmc_shapley"]
                if (smoke or n in N_SAMPLING)
                else ["knn_shapley", "loo"]
            )
            for noise in noises:
                for method in methods:
                    combos.append((ds, n, noise, method))

    total = len(combos)
    t_start = time.perf_counter()
    print(f"[START] Εκκίνηση {'SMOKE ' if smoke else ''}πειραμάτων: {total} συνδυασμοί")

    for idx, (ds, n, noise, method) in enumerate(combos, start=1):
        noise_pct = int(round(noise * 100))
        stem = f"{ds}_n{n}_noise{noise_pct}_{method}"
        out_json = runs_dir / f"{stem}.json"
        out_npz = runs_dir / f"{stem}.npz"

        is_conv = (
            (not smoke)
            and method == "tmc_shapley"
            and ds == CONVERGENCE_SPEC["dataset"]
            and n == CONVERGENCE_SPEC["train_count"]
            and noise == CONVERGENCE_SPEC["noise_rate"]
        )
        if smoke:
            tmc_perms = 4 if method == "tmc_shapley" else 0
            n_timing = 2
            eval_seeds = seeds
        else:
            tmc_perms = get_tmc_perms(ds, n, noise) if method == "tmc_shapley" else 0
            n_timing = TIMING_RUNS
            eval_seeds = seeds

        # Υπάρχον αποτέλεσμα: SKIP αν είναι πλήρες, συμπλήρωση timing runs αν έχει
        # ίδιες ρυθμίσεις αλλά λιγότερα runs, αλλιώς πλήρες ξανατρέξιμο.
        if out_json.exists() and not force:
            old = json.loads(out_json.read_text(encoding="utf-8"))
            if old["tmc_perms"] == tmc_perms:
                n_old = old["timing"]["n_runs"]
                if n_old >= n_timing:
                    print(f"[{idx}/{total}] SKIP (υπάρχει ήδη): {stem}")
                    continue
                print(f"[{idx}/{total}] EXTEND {stem} | timing_runs {n_old} -> {n_timing}")
                record = _extend_timing(old, stem, n_timing, tmp_dir, out_npz)
                out_json.write_text(json.dumps(record, indent=2), encoding="utf-8")
                _aggregate_all(runs_dir, results_dir)
                print(f"   -> time_med={record['timing']['median']:.2f}s")
                continue

        print(
            f"[{idx}/{total}] RUN {stem} | tmc_perms={tmc_perms} | "
            f"timing_runs={n_timing} | seeds={eval_seeds}"
        )

        # 1. Warm-up + μνήμη μόνο στα ελαφριά configs (ο χρόνος του απορρίπτεται).
        #    Στα βαριά (is_heavy) τη μνήμη τη μετρά το 1ο timing run.
        heavy = is_heavy(method, ds, n)
        warm = None
        if not heavy:
            warm = _spawn_worker(
                ds,
                n,
                noise,
                method,
                seed=eval_seeds[0],
                tmc_perms=tmc_perms,
                measure_memory=True,
                return_perm_history=False,
                tmp_dir=tmp_dir,
                tag=f"{stem}_warmup",
            )

        # 2. Καθαρά timing runs (χωρίς μέτρηση μνήμης), παράλληλα έως MAX_WORKERS
        run_seeds = [eval_seeds[i % len(eval_seeds)] for i in range(n_timing)]
        capture_hist_for = set(eval_seeds) if (is_conv or (smoke and method == "tmc_shapley")) else set()

        timing_results = [None] * n_timing
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {}
            for r_idx, s in enumerate(run_seeds):
                need_hist = s in capture_hist_for
                if need_hist:
                    capture_hist_for.remove(s)
                fut = pool.submit(
                    _spawn_worker,
                    ds,
                    n,
                    noise,
                    method,
                    seed=s,
                    tmc_perms=tmc_perms,
                    measure_memory=(heavy and r_idx == 0),
                    return_perm_history=need_hist,
                    tmp_dir=tmp_dir,
                    tag=f"{stem}_r{r_idx}_s{s}",
                )
                futures[fut] = r_idx
            for fut in as_completed(futures):
                timing_results[futures[fut]] = fut.result()

        mem_src = warm if warm is not None else timing_results[0]

        # Συλλογή τιμών ανά seed
        values_by_seed = {}
        hist_by_seed = {}
        for r in timing_results:
            s = r["seed"]
            if s not in values_by_seed:
                values_by_seed[s] = r["data_values"]
            if "perm_history" in r and s not in hist_by_seed:
                hist_by_seed[s] = r["perm_history"]

        ordered_vals = [values_by_seed[s] for s in eval_seeds]

        # 3. Υπολογισμός μετρικών ποιότητας (Noisy-label P/R/F1 & Point Removal)
        fetcher = load_dataset(ds, train_count=n, noise_rate=noise)
        x_tr, y_tr, _, _, x_te, y_te = fetcher.datapoints

        nl_per_seed = {}
        pr_per_seed = {}
        for s, vals in zip(eval_seeds, ordered_vals):
            nl_per_seed[str(s)] = noisy_label_metrics(vals, fetcher.noisy_train_indices)
            pr_per_seed[str(s)] = point_removal_curve(
                vals, x_tr, y_tr, x_te, y_te, random_state=s
            )

        f1s = [nl_per_seed[str(s)]["f1"] for s in eval_seeds]
        precs = [nl_per_seed[str(s)]["precision"] for s in eval_seeds]
        recs = [nl_per_seed[str(s)]["recall"] for s in eval_seeds]
        h2l_mat = np.array([pr_per_seed[str(s)]["high_to_low"] for s in eval_seeds])
        l2h_mat = np.array([pr_per_seed[str(s)]["low_to_high"] for s in eval_seeds])

        sp = (
            spearman_stability(ordered_vals)
            if len(ordered_vals) > 1
            else {"pairwise": [], "mean": 1.0, "std": 0.0}
        )
        clean_times = [r["wall_time_sec"] for r in timing_results]
        evals_list = [r["utility_evals"] for r in timing_results]

        record = {
            "dataset": ds,
            "n": n,
            "noise_rate": noise,
            "method": method,
            "tmc_perms": tmc_perms,
            "seeds": eval_seeds,
            "noisy_label": {
                "per_seed": nl_per_seed,
                "precision_mean": float(np.mean(precs)),
                "recall_mean": float(np.mean(recs)),
                "f1_mean": float(np.mean(f1s)),
                "f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
            },
            "point_removal": {
                "fractions": pr_per_seed[str(eval_seeds[0])]["fractions"],
                "per_seed": pr_per_seed,
                "high_to_low_mean": h2l_mat.mean(axis=0).tolist(),
                "high_to_low_std": (
                    h2l_mat.std(axis=0, ddof=1).tolist()
                    if len(eval_seeds) > 1
                    else [0.0] * h2l_mat.shape[1]
                ),
                "low_to_high_mean": l2h_mat.mean(axis=0).tolist(),
                "low_to_high_std": (
                    l2h_mat.std(axis=0, ddof=1).tolist()
                    if len(eval_seeds) > 1
                    else [0.0] * l2h_mat.shape[1]
                ),
            },
            "spearman": sp,
            "timing": {
                **summarize_timings(clean_times),
                "raw_sec": clean_times,
            },
            "memory": {
                "peak_rss_mb": mem_src["peak_rss_mb"],
                "peak_delta_mb": mem_src["peak_delta_mb"],
            },
            "utility_evals": {
                "raw": evals_list,
                "mean": float(np.mean(evals_list)),
                "median": float(np.median(evals_list)),
            },
        }

        npz_save = {f"values_seed_{s}": vals for s, vals in zip(eval_seeds, ordered_vals)}
        if hist_by_seed:
            ordered_hists = [hist_by_seed[s] for s in eval_seeds]
            conv = _compute_convergence(
                ordered_hists,
                eval_seeds,
                fetcher.noisy_train_indices,
                [2, 4] if smoke else TMC_CONVERGENCE_CHECKPOINTS,
            )
            record["convergence"] = conv
            if not smoke:
                (results_dir / "convergence.json").write_text(
                    json.dumps(conv, indent=2), encoding="utf-8"
                )
            for s, h in zip(eval_seeds, ordered_hists):
                npz_save[f"perm_history_seed_{s}"] = h

        np.savez_compressed(out_npz, **npz_save)
        out_json.write_text(json.dumps(record, indent=2), encoding="utf-8")
        _aggregate_all(runs_dir, results_dir)

        print(
            f"   -> F1={record['noisy_label']['f1_mean']:.3f} | "
            f"Spearman={sp['mean']:.3f} | "
            f"time_med={record['timing']['median']:.2f}s | "
            f"mem=+{mem_src['peak_delta_mb']:.1f}MB"
        )

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    print(f"[DONE] Ολοκληρώθηκε σε {elapsed_min:.1f} λεπτά. Αποτελέσματα: {results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--n", type=int)
    parser.add_argument("--noise", type=float)
    parser.add_argument("--method", type=str)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--tmc-perms", type=int, default=200)
    parser.add_argument("--measure-memory", action="store_true")
    parser.add_argument("--return-perm-history", action="store_true")
    parser.add_argument("--out-json", type=str)
    parser.add_argument("--out-npz", type=str)
    parsed = parser.parse_args()

    if parsed.worker:
        _run_single_worker(parsed)
    else:
        run_all(smoke=parsed.smoke, force=parsed.force)