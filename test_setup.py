import time
from opendataval.dataloader import DataFetcher
from opendataval.dataval import LeaveOneOut, KNNShapley
from opendataval.model import ModelFactory

print("Φόρτωση μικρού δείγματος electricity...")
fetcher = DataFetcher.setup(
    dataset_name="electricity",
    force_download=False,
    random_state=42,
    train_count=100,
    valid_count=50,
    test_count=50,
    add_noise="mix_labels",
    noise_kwargs={"noise_rate": 0.10},
)

model = ModelFactory("sklogreg", fetcher=fetcher)

for evaluator in [LeaveOneOut(random_state=42), KNNShapley(k_neighbors=10, random_state=42)]:
    t0 = time.perf_counter()
    evaluator.train(fetcher, model)
    dt = time.perf_counter() - t0
    values = evaluator.data_values
    print(f"[OK] {evaluator.__class__.__name__} | time={dt:.3f}s | shape={values.shape} | min={values.min():.4f} | max={values.max():.4f}")
