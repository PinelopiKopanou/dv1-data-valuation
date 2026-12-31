import ctypes
import gc
import numpy as np
import torch
from sklearn.decomposition import PCA
from torch.utils.data import Subset
from opendataval.dataloader import DataFetcher, Register
from opendataval.dataloader.noisify import mix_labels
from opendataval.dataloader.util import FolderDataset
from src.config import DATASETS, VALID_COUNT, TEST_COUNT, PCA_DIM

DATA_SEED = 42  # Σταθερός σπόρος για train/valid/test split & label noise

# Fix για bug του opendataval==1.3.0: όταν φορτώνει cached cifar10-embeddings,
# επιστρέφει τα labels ως Python list αντί για numpy array.
_patched = False
for _cls in (Register, DataFetcher):
    for _val in vars(_cls).values():
        if isinstance(_val, dict) and "cifar10-embeddings" in _val:
            _reg = _val["cifar10-embeddings"]
            if getattr(_reg, "label_transform", None) is not None:
                _orig = _reg.label_transform
                _reg.label_transform = lambda lab, _fn=_orig: _fn(np.asarray(lab))
                _patched = True
                break
    if _patched:
        break


class _TensorDataFetcher(DataFetcher):
    """Υποκλάση του DataFetcher που επιστρέφει υλοποιημένα torch.Tensor στο .datapoints."""

    @property
    def datapoints(self):
        return self._cached_datapoints


def _materialize_folder_subset(sub: Subset) -> torch.Tensor:
    """Subset ενός FolderDataset (cifar10 embeddings): κάθε batch αρχείο φορτώνεται μία φορά.

    Η φόρτωση σημείο-σημείο ξαναδιαβάζει batches χιλιάδες φορές (cache 5 batches)
    και φουσκώνει τη μνήμη της διεργασίας (~4.9 GB στο n=10000). Ίδια δεδομένα, ίδια σειρά.
    """
    ds, idx = sub.dataset, np.asarray(sub.indices)
    sizes = np.asarray(ds.sizes)
    batch_of = np.searchsorted(sizes, idx, side="right") - 1
    out = torch.empty((len(idx), *ds.get_batch(0).shape[1:]), dtype=torch.float32)
    for b in np.unique(batch_of):
        pos = np.nonzero(batch_of == b)[0]
        out[pos] = ds.get_batch(int(b))[idx[pos] - sizes[b]].float()
    return out


def _materialize_tensor(x):
    if isinstance(x, Subset) and isinstance(x.dataset, FolderDataset):
        return _materialize_folder_subset(x)
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, np.ndarray):
        return torch.as_tensor(x)
    return torch.stack([torch.as_tensor(x[i]) for i in range(len(x))], dim=0).float()


def _apply_pca(x_tr, x_va, x_te, n_components, seed):
    """PCA με fit ΜΟΝΟ στο train set, μετά transform σε train/valid/test."""
    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(x_tr.numpy())

    def _tf(x):
        return torch.as_tensor(pca.transform(x.numpy()), dtype=torch.float32)

    explained = float(pca.explained_variance_ratio_.sum())
    return _tf(x_tr), _tf(x_va), _tf(x_te), explained


def _mix_train_labels_only(fetcher, noise_rate):
    """Θόρυβος ΜΟΝΟ στο train: καλεί mix_labels και επαναφέρει καθαρό y_valid."""
    clean_y_valid = np.array(fetcher.y_valid, copy=True)
    out = mix_labels(fetcher, noise_rate=noise_rate)
    out["y_valid"] = clean_y_valid
    return out


def load_dataset(
    dataset_name: str,
    train_count: int,
    noise_rate: float,
    valid_count: int = VALID_COUNT,
    test_count: int = TEST_COUNT,
    data_seed: int = DATA_SEED,
) -> DataFetcher:
    """Φορτώνει dataset με σταθερό split και mix_labels θόρυβο μόνο στο train set."""
    fetcher = DataFetcher.setup(
        dataset_name=dataset_name,
        force_download=False,
        random_state=data_seed,
        train_count=train_count,
        valid_count=valid_count,
        test_count=test_count,
        add_noise=_mix_train_labels_only,
        noise_kwargs={"noise_rate": noise_rate},
    )

    x_tr, y_tr, x_va, y_va, x_te, y_te = fetcher.datapoints
    if not isinstance(x_tr, torch.Tensor):
        fetcher._cached_datapoints = (
            _materialize_tensor(x_tr),
            _materialize_tensor(y_tr),
            _materialize_tensor(x_va),
            _materialize_tensor(y_va),
            _materialize_tensor(x_te),
            _materialize_tensor(y_te),
        )
        fetcher.__class__ = _TensorDataFetcher

    if dataset_name == "cifar10-embeddings":
        x_tr, y_tr, x_va, y_va, x_te, y_te = fetcher.datapoints
        x_tr, x_va, x_te, explained = _apply_pca(x_tr, x_va, x_te, PCA_DIM, data_seed)
        fetcher._cached_datapoints = (x_tr, y_tr, x_va, y_va, x_te, y_te)
        fetcher.pca_explained_variance = explained
        # Επιστροφή της προσωρινής μνήμης φόρτωσης/PCA στο λειτουργικό, ώστε η μέτρηση
        # μνήμης της μεθόδου να μην «κρύβεται» σε ήδη δεσμευμένη μνήμη της διεργασίας
        gc.collect()
        ctypes.CDLL("libc.so.6").malloc_trim(0)

    return fetcher


if __name__ == "__main__":
    print("=== Έλεγχος και των 3 datasets (N=500, noise=10%) ===")
    for name in DATASETS:
        print(f"\nΦόρτωση: {name} ...")
        fetcher = load_dataset(name, train_count=500, noise_rate=0.10)
        x_tr, y_tr, x_va, y_va, x_te, y_te = fetcher.datapoints
        noisy_idx = np.asarray(fetcher.noisy_train_indices)
        total_samples = len(fetcher.covar)
        print(
            f"[OK] {name} | total={total_samples} | "
            f"x_train={tuple(x_tr.shape)} | y_train={tuple(y_tr.shape)} | "
            f"noisy={len(noisy_idx)}/{len(x_tr)} ({len(noisy_idx)/len(x_tr):.1%})"
        )
