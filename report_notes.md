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
- **Repository URL:** (θα μπει μόλις ανέβει στο GitHub/GitLab)
- **Commit Hash / Tag:** (θα μπει στο τελικό submission)
- **Fixed Random Seeds:** `[42, 123, 999]`

## 3. Μεθοδολογία Μετρήσεων
- **Timing runs:** 5 επαναλήψεις ανά μέτρηση χρόνου
- **Warm-up:** 1 εκτέλεση που απορρίπτεται (warm run)
- **Στατιστικά:** Διάμεσος (median) + 95% Confidence Interval (ή std)
- **Utility Model:** Logistic Regression (`sklogreg`, κοινό για όλες τις μεθόδους)
