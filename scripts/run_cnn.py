import argparse, os, time
from pathlib import Path

import pandas as pd

from detector.evaluate import metrics_by_generator
from detector.train_cnn import predict_cnn, train

ap = argparse.ArgumentParser()
ap.add_argument("--proc", required=True)
ap.add_argument("--batch_size", type=int, default=64)
a = ap.parse_args()

t0 = time.time()
m = pd.read_csv(f"{a.proc}/manifest.csv")
out = train(m, Path("models/cnn_A.pt"), batch_size=a.batch_size)
te = m[m.split == "test"][["path", "label", "generator"]].copy()
te["score"] = predict_cnn(out, te.path.tolist())
os.makedirs("results", exist_ok=True)
te.to_csv("results/scores_A.csv", index=False)
met = metrics_by_generator(te)
met.to_csv("results/metrics_A.csv", index=False)
print(met, f"\nruntime {time.time() - t0:.0f}s")
