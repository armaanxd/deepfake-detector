import hashlib
import logging
import random
from pathlib import Path

import pandas as pd
from PIL import Image

from detector.preprocess import preprocess

log = logging.getLogger(__name__)
GENERATORS = ["sd14", "sd15", "midjourney", "adm", "glide", "wukong", "vqdm", "biggan"]
COLS = ["path", "label", "generator", "split", "sha1"]


def sha1_file(p: Path) -> str:
    return hashlib.sha1(Path(p).read_bytes()).hexdigest()


def _sample(files: list[Path], n: int, rng: random.Random, tag: str) -> list[Path]:
    if len(files) < n:
        log.warning("%s: only %d files, wanted %d", tag, len(files), n)
        n = len(files)
    return rng.sample(files, n)


def build_manifest(raw_root: Path, n_train=5000, n_val=500, n_test=500, seed=0,
                   carved: frozenset = frozenset()) -> pd.DataFrame:
    raw_root, rows = Path(raw_root), []
    for gen in GENERATORS:
        for cls, label in (("nature", 0), ("ai", 1)):
            rng = random.Random(seed)
            ls = lambda src: sorted((raw_root / gen / src / cls).glob("*"))
            tag = f"{gen}/{cls}"
            if gen == "sd14":
                picked = _sample(ls("train"), n_train + n_val, rng, tag)
                rows += [(p, label, gen, "train") for p in picked[:n_train]]
                rows += [(p, label, gen, "val") for p in picked[n_train:]]
            test_src = "train" if gen in carved else "val"
            rows += [(p, label, gen, "test") for p in _sample(ls(test_src), n_test, rng, tag)]
    df = pd.DataFrame(rows, columns=["path", "label", "generator", "split"])
    df["sha1"] = [sha1_file(p) for p in df.path]
    # Real ImageNet images repeat across subsets: earlier split wins (train>val>test), first row wins within a split.
    rank = df.split.map({"train": 0, "val": 1, "test": 2})
    out = df.iloc[rank.argsort(kind="stable")].drop_duplicates("sha1")
    if len(out) < len(df):
        log.warning("dropped %d duplicate-sha1 rows", len(df) - len(out))
    return out.sort_index().reset_index(drop=True)[COLS]


def check_no_leakage(df: pd.DataFrame) -> None:
    bad = df.groupby("sha1").split.nunique()
    if (bad > 1).any():
        raise ValueError(f"{(bad > 1).sum()} sha1 hashes appear in more than one split")


def materialize(df: pd.DataFrame, out_root: Path, match_format: bool, seed=0) -> pd.DataFrame:
    out_root, keep, skipped = Path(out_root), [], 0
    paths = []
    for r in df.itertuples():
        dst = out_root / r.split / r.generator / str(r.label) / f"{r.sha1}.jpg"
        rng = random.Random(f"{seed}-{r.sha1}")  # per-row so skips do not shift later rows
        try:
            with Image.open(r.path) as im:
                out = preprocess(im, bool(r.label), match_format, rng)
        except Exception as e:  # incl. UnidentifiedImageError, OSError, DecompressionBombError
            log.warning("skip %s: %s", r.path, e)
            skipped += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        out.save(dst, "JPEG", quality=95)
        keep.append(r.Index)
        paths.append(str(dst))
    log.info("materialize: skipped %d", skipped)
    res = df.loc[keep].copy()
    res["path"] = paths
    return res.reset_index(drop=True)
