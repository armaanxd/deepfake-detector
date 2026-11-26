"""Stream a class-balanced subset of nebula/GenImage-arrow into data/raw/<gen>/{train,val}/{ai,nature}/.

Original file bytes are written as-is (real=JPEG, fake=PNG mostly). Resumable: existing files count toward quota.
Train is fetched for sd14 only (the training generator); all 8 generators get val (mirror calls it `test`).
"""
import argparse, math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
from huggingface_hub import HfApi, HfFileSystem

REPO = "nebula/GenImage-arrow"
GENS = {"sd14": "stable_diffusion_v_1_4", "sd15": "stable_diffusion_v_1_5", "midjourney": "Midjourney",
        "adm": "ADM", "glide": "glide", "wukong": "wukong", "vqdm": "VQDM", "biggan": "BigGAN"}
CLASSES = ("nature", "ai")  # index = label: 0 real, 1 fake


def count(d):
    return len(list(d.glob("*"))) if d.exists() else 0


def fetch(out, key, split, quota, shards):
    base = out / key / ("val" if split == "test" else split)
    if all(count(base / c) >= quota for c in CLASSES):
        return
    have = dict.fromkeys(CLASSES, 0)  # re-streamed from shard 0, so existing files are counted as they are seen
    for c in CLASSES:
        (base / c).mkdir(parents=True, exist_ok=True)
    n = len(shards)
    # test shards are sorted by label (nature first, ai last): alternate from both ends
    order = [i for k in range(math.ceil(n / 2)) for i in dict.fromkeys((k, n - 1 - k))] if split == "test" else range(n)
    fs = HfFileSystem()
    for i in order:
        with fs.open(f"datasets/{REPO}/{shards[i]}", "rb") as f:
            for batch in pa.ipc.open_stream(f):
                d = batch.to_pydict()
                for path, img, lab in zip(d["image_path"], d["image"], d["label"]):
                    c = CLASSES[lab]
                    if have[c] >= quota:
                        continue
                    p = base / c / Path(path).name
                    if not p.exists():
                        p.with_suffix(p.suffix + ".tmp").write_bytes(img)
                        p.with_suffix(p.suffix + ".tmp").rename(p)
                    have[c] += 1
                if all(have[c] >= quota for c in CLASSES):
                    return
    print(f"WARN {key}/{split}: only {have}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--per-class", type=int, default=6000, help="sd14 train images per class (before margin)")
    ap.add_argument("--val-per-class", type=int, default=1000)
    ap.add_argument("--margin", type=float, default=1.2)
    a = ap.parse_args()
    out = Path(a.out)
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    jobs = [("sd14", "train", math.ceil(a.per_class * a.margin))] + [(k, "test", a.val_per_class) for k in GENS]
    with ThreadPoolExecutor(4) as ex:
        futs = []
        for key, split, quota in jobs:
            pre = f"data/{split}/{GENS[key]}/"
            shards = sorted(f for f in files if f.startswith(pre) and f.endswith(".arrow"))
            futs.append(ex.submit(fetch, out, key, split, quota, shards))
        for f in futs:
            f.result()
    for key in GENS:
        for split in ("train", "val"):
            for c in CLASSES:
                n = count(out / key / split / c)
                if n:
                    print(f"{key}/{split}/{c}: {n}")


if __name__ == "__main__":
    main()
