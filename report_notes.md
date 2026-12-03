# Σημειώσεις Αναφοράς — Εργασία 5 (DV1)

## 1. Υλικό & Λογισμικό (Hardware & Software Report)
- **Μοντέλο CPU:** Intel(R) Core(TM) i5-1035G1 CPU @ 1.00GHz
- **Πυρήνες / Threads:** 4 physical cores / 8 logical CPUs (threads)
- **Υποστήριξη SIMD:** AVX2, AVX-512 (avx512f, avx512dq, avx512bw, avx512vl, avx512_vnni)
- **RAM:** 5.8 GiB allocated στο WSL2 (16 GiB Swap) *(συμπλήρωσε εδώ και τη συνολική RAM του laptop, π.χ. 12 GB)*
- **Τύπος Δίσκου:** SSD *(έλεγξε αν είναι NVMe SSD)*
- **Λειτουργικό Σύστημα:** Ubuntu Linux via WSL2 (`Linux 6.18.58.1-microsoft-standard-WSL2 x86_64`)
- **Έκδοση Python:** Python 3.10.22 (σε `venv`)
- **Βασικές Βιβλιοθήκες:** `opendataval==1.3.0`, `scikit-learn==1.3.2`, `scipy==1.13.1`, `numpy==1.25.2`, `pandas==1.5.3`, `matplotlib==3.10.9`, `psutil==7.2.2`, `torch==2.1.2` (πλήρης λίστα στο `requirements.txt`)

## 2. Αναπαραγωγιμότητα (Reproducibility)
- **Repository URL:** https://github.com/PinelopiKopanou/dv1-data-valuation
- **Commit Hash / Tag:** (θα μπει στο τελικό submission)
- **Fixed Random Seeds:** `[42, 123, 999]`

## 3. Μεθοδολογία Μετρήσεων
- **Χρόνος & μνήμη:** κάθε run σε νέα διεργασία (1 thread). Μνήμη με `psutil` (δειγματοληψία RSS κάθε 10 ms → `peak_rss_mb`, `peak_delta_mb`). Στα ελαφριά configs (5 timing runs): 1 warm-up run μετρά τη μνήμη και ο χρόνος του απορρίπτεται· ακολουθούν 5 καθαρά timing runs χωρίς μέτρηση μνήμης. Στα βαριά configs (λιγότερα από 5 timing runs): χωρίς warm-up, λόγω κόστους· τη μνήμη τη μετρά το 1ο timing run.
- **Επαναλήψεις χρόνου:** 5 runs σε όλα τα γρήγορα (`KNN-Shapley` παντού, `LOO` σε `n=500` και tabular `n=2000`, `TMC` σε tabular `n=500`), 3 runs (τα 3 seeds) στα βαριά `TMC` (`n=2000` και `cifar10 n=500`), 1 run στα βαριά ντετερμινιστικά `LOO` (`n=10000` και `cifar10 n=2000`).
- **Μεταθέσεις TMC-Shapley:** 200 σε tabular `n=500` και στο dataset σύγκλισης (`electricity`, `n=2000`, `noise=10%`), 100 στο `cifar10 n=500`, 50 στα υπόλοιπα `n=2000`.
- **Παράλληλη εκτέλεση:** 3 processes (1 ανά seed), με 1 thread το καθένα.
- **Στατιστικά:** Διάμεσος (median) + 95% Confidence Interval (ή std).
- **Utility Model:** Logistic Regression (`sklogreg`, κοινό για όλες τις μεθόδους εκτός `KNN-Shapley`).

## 4. Δεδομένα & Προεπεξεργασία
- **Split:** σταθερό με `DATA_SEED=42` για όλες τις μεθόδους. Valid = 500, Test = 1000 σημεία.
- **Θόρυβος:** `mix_labels` του OpenDataVal (κάθε αλλοιωμένη ετικέτα αλλάζει σίγουρα σε άλλη κλάση),
  εφαρμοσμένο **μόνο στο train set** μέσω `_mix_train_labels_only` (`src/data.py`).
  Το validation set μένει καθαρό, ώστε το utility (accuracy στο validation) να μετριέται σε σωστές ετικέτες.
  Τα noisy indices είναι γνωστά (`fetcher.noisy_train_indices`).
- **Seeds μεθόδων** `[42, 123, 999]`: αλλάζουν ΜΟΝΟ την τυχαιότητα της μεθόδου, όχι το split/θόρυβο.
- **CIFAR10 embeddings:** ResNet50 (ImageNet weights), 2048-d, υπολογισμένα μία φορά
  με `precompute_cifar10.py` (CPU). Τα πειράματα δεν χρειάζονται GPU.
- **PCA 2048→64** στο cifar10 (fit ΜΟΝΟ στο train, transform σε valid/test).
  Explained variance = 63.9%. Λόγος: χρόνος fit (n=2000) από ~16.3 s → ~0.23 s.
- **Patch στο opendataval 1.3.0** (`src/data.py`): τα labels του cifar10 επιστρέφονταν ως list → μετατροπή σε numpy.

## 5. Ρυθμίσεις μεθόδων (non-default / σημαντικές)
- **Utility:** `sklogreg` = sklearn LogisticRegression με defaults (max_iter=100), μετρική = accuracy στο validation.
  Αν ένα υποσύνολο δεν περιέχει όλες τις κλάσεις → DummyClassifier (most frequent). Μετράει κι αυτό ως utility evaluation.
- **TMC-Shapley:** `GrTMCSampler` με `gr_threshold=0` ώστε να τρέχει ακριβώς N μεταθέσεις (χωρίς πρόωρο σταμάτημα),
  `min_cardinality=5`. Truncation του opendataval: σταματά τη μετάθεση μετά από 10 διαδοχικά ~μηδενικά increments
  (διαφορετικό από τον κανόνα των Ghorbani & Zou). Οι τελικές τιμές και τα checkpoints σύγκλισης υπολογίζονται
  με τον ίδιο κλασικό Monte Carlo estimator (μέσος όρος marginal increments ανά μετάθεση, `perm_history[:k].mean(axis=0)`).
- **KNN-Shapley:** κλειστός τύπος, k=10. ΔΕΝ χρησιμοποιεί logistic regression (εξαίρεση στο «ίδιο utility model»).
- **LOO & KNN-Shapley είναι ντετερμινιστικές** → Spearman μεταξύ seeds = 1 (αναμενόμενο, όχι σφάλμα).

## 6. Μετρήσεις χρόνου ανά fit (n=2000, fit+predict)
| dataset | ms/fit @500 | ms/fit @2000 |
|---|---|---|
| electricity | 11.6 | 55.1 |
| 2dplanes | 6.0 | 56.1 |
| cifar10 (PCA 64) | 73.8 | 231.5 |

## 7. Ανοιχτά (θα συμπληρωθούν)
- Μέτρηση χρόνου ΧΩΡΙΣ tracemalloc, μνήμη χωριστά (βήμα 3)
- Τελικός αριθμός μεταθέσεων TMC / ποια runs χωράνε στο budget (βήμα 4)