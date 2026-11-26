import os
import zlib

from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


def metadata_features(path: str) -> dict:
    with Image.open(path) as img:
        q = getattr(img, "quantization", None)  # only JPEGs have it
        return {
            "is_jpeg": int(img.format == "JPEG"),
            "width": img.width,
            "height": img.height,
            "file_bytes": os.path.getsize(path),
            "qtable_hash": zlib.crc32(repr(sorted(q.items())).encode()) if q else 0,
        }


def _X(df):
    import pandas as pd
    return pd.DataFrame([metadata_features(p) for p in df["path"]])


def metadata_baseline_auc(train_df, test_df) -> float:
    clf = HistGradientBoostingClassifier().fit(_X(train_df), train_df["label"])
    return float(roc_auc_score(test_df["label"], clf.predict_proba(_X(test_df))[:, 1]))
