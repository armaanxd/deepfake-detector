import pandas as pd

from detector.shortcut import metadata_baseline_auc

rows = []
for stage, d in [("raw", "data"), ("proc_match", "data/proc_match"), ("proc_nomatch", "data/proc_nomatch")]:
    m = pd.read_csv(f"{d}/manifest.csv")
    auc = metadata_baseline_auc(m[m.split == "train"], m[(m.split == "test") & (m.generator == "sd14")])
    print(stage, auc)
    rows.append({"stage": stage, "auc": auc})
pd.DataFrame(rows).to_csv("results/shortcut_metadata.csv", index=False)
