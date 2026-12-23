"""Step 4.3: did each participant do the task? Uses event tables only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/ds002893")
WINDOW = (0.2, 1.2)  # seconds after a target in which a press counts
OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)

rows = []
for path in sorted(ROOT.glob("sub-*/eeg/*_events.tsv")):
    ev = pd.read_csv(path, sep="\t")
    subject = path.name.split("_")[0]
    targets = ev[(ev["task_role"] == "infrequent_stimulus") & (ev["attention_status"] == "attended")]
    presses = ev.loc[ev["event_type"] == "button_press", "onset"].to_numpy()
    used = np.zeros(len(presses), dtype=bool)
    for onset, condition in zip(targets["onset"], targets["condition"]):
        free = np.where(~used & (presses >= onset + WINDOW[0]) & (presses <= onset + WINDOW[1]))[0]
        hit = len(free) > 0
        rt = presses[free[0]] - onset if hit else np.nan
        if hit:
            used[free[0]] = True
        rows.append((subject, "shift" if condition == "shift_attention" else "focused", "target", hit, rt))
    for condition in ev.loc[ev["event_type"] == "button_press", "condition"][~used]:
        rows.append((subject, "shift" if condition == "shift_attention" else "focused", "extra", False, np.nan))

d = pd.DataFrame(rows, columns=["subject", "block", "kind", "hit", "rt"])
t = d[d["kind"] == "target"].groupby(["subject", "block"]).agg(
    targets=("hit", "size"), hit_rate=("hit", "mean"), median_rt_s=("rt", "median"))
extra = d[d["kind"] == "extra"].groupby(["subject", "block"]).size()
t["extra_presses"] = extra.reindex(t.index, fill_value=0)
t.round(3).to_csv(OUT / "behaviour.csv")

print("participants:", d["subject"].nunique())
for block, g in t.groupby(level="block"):
    print(f"\n== {block} blocks (min / median / max)")
    for col in ("targets", "hit_rate", "median_rt_s", "extra_presses"):
        print(f"{col:<15}{g[col].min():>9.2f}{g[col].median():>9.2f}{g[col].max():>9.2f}")

focused = t.xs("focused", level="block")
low = focused[focused["hit_rate"] < 0.5]
print("\nparticipants under 50% hits in focused blocks:", len(low))
if len(low):
    print(low.round(2).to_string())
