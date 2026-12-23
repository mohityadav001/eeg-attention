"""Step 2.3: compare the EEGLAB .set files with the BIDS tables. Reads only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pymatreader import read_mat

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/ds002893").expanduser()
OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)


def load_header(path):
    """EEGLAB stores fields either inside an 'EEG' struct or at the top level."""
    content = read_mat(str(path))
    return content.get("EEG", content)


set_files = sorted(ROOT.glob("sub-*/eeg/*_eeg.set"))
if not set_files:
    sys.exit(f"No .set files found under {ROOT.resolve()}")

rows = []
for i, set_path in enumerate(set_files):
    base = str(set_path)[: -len("_eeg.set")]
    print(f"[{i + 1}/{len(set_files)}] {set_path.name}", flush=True)
    eeg = load_header(set_path)
    tsv = pd.read_csv(base + "_events.tsv", sep="\t")

    n_channels, n_samples = int(eeg["nbchan"]), int(eeg["pnts"])
    latency = np.sort(np.atleast_1d(np.asarray(eeg["event"]["latency"], dtype=float)))
    sample = tsv["sample"].to_numpy(dtype=float)
    # distance from each table event to the nearest event inside the .set file
    idx = np.clip(np.searchsorted(latency, sample), 1, len(latency) - 1)
    distance = np.minimum(np.abs(sample - latency[idx]), np.abs(sample - latency[idx - 1]))

    if i == 0:
        print("== A. First recording header")
        print("fields:", sorted(eeg.keys()))
        print("event fields:", sorted(eeg["event"].keys()))
        for field in ("ref", "comments", "history"):
            print(f"\n-- {field}:", str(eeg.get(field, "absent"))[:1500])
        if "type" in eeg["event"]:
            types = pd.Series([str(t) for t in np.atleast_1d(eeg["event"]["type"])])
            print("\n-- event types in .set:", types.value_counts().head(25).to_dict())

    fdt = Path(base + "_eeg.fdt")
    rows.append({
        "recording": set_path.name[: -len("_eeg.set")],
        "ref": str(eeg.get("ref", "absent"))[:40],
        "srate": round(float(eeg["srate"]), 3),
        "data_size_ok": fdt.stat().st_size == n_channels * n_samples * 4,
        "events_tsv": len(tsv),
        "events_set": len(latency),
        "tsv_matched": float(np.mean(distance <= 0.5)),
        "samples_in_range": bool((sample >= 1).all() and (sample <= n_samples).all()),
    })

report = pd.DataFrame(rows)
report.to_csv(OUT / "signal_file_check.csv", index=False)

print("\n== B. All recordings")
print("checked:", len(report))
print("data size matches header:", int(report["data_size_ok"].sum()))
print("all event samples inside recording:", int(report["samples_in_range"].sum()))
print("lowest share of table events found in .set:", round(report["tsv_matched"].min(), 4))
print("largest event count difference (.set - table):",
      int((report["events_set"] - report["events_tsv"]).abs().max()))
print("reference values:", report["ref"].value_counts().to_dict())
