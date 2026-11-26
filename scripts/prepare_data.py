import logging
from pathlib import Path

from detector.data import build_manifest, check_no_leakage, materialize

logging.basicConfig(level=logging.INFO)
data = Path("data")
df = build_manifest(data / "raw")
check_no_leakage(df)
df.to_csv(data / "manifest.csv", index=False)
print("raw manifest", len(df))
print(df.groupby(["split", "generator", "label"]).size().to_string())
for name, match in (("proc_match", True), ("proc_nomatch", False)):
    out = materialize(df, data / name, match_format=match)
    out.to_csv(data / name / "manifest.csv", index=False)
    print(name, len(out), "rows; skipped", len(df) - len(out))
