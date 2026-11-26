import argparse, os, time

import joblib
import numpy as np
import pandas as pd

from detector import clip_probe as cp
from detector.evaluate import metrics_by_generator

ap = argparse.ArgumentParser()
ap.add_argument("--proc", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--batch_size", type=int, default=64)
a = ap.parse_args()

t0 = time.time()
m = pd.read_csv(f"{a.proc}/manifest.csv")
cache = f"data/feats_{a.tag}.npy"
if os.path.exists(cache) and len(np.load(cache, mmap_mode="r")) == len(m):
    X = np.load(cache)
else:
    model, tf = cp.load_clip()
    X = cp.extract_features(m.path.tolist(), model, tf, batch_size=a.batch_size)
    np.save(cache, X)
tr, va, te = (m.split == s for s in ("train", "val", "test"))
probe = cp.fit_probe(X[tr], m.label[tr].values, X[va], m.label[va].values)
print("device", cp.pick_device(), "chosen C", probe.C)
out = m[te][["path", "label", "generator"]].copy()
out["score"] = cp.score(probe, X[te])
os.makedirs("results", exist_ok=True)
out.to_csv(f"results/scores_B_{a.tag}.csv", index=False)
met = metrics_by_generator(out)
met.to_csv(f"results/metrics_B_{a.tag}.csv", index=False)
print(met, f"\nruntime {time.time() - t0:.0f}s")
if a.tag == "match":
    os.makedirs("models", exist_ok=True)
    joblib.dump(probe, "models/probe_B.joblib")
