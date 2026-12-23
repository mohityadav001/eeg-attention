"""Step 4.2: quality checks on all recordings, task periods only. Reads only."""
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from eegattn.config import load_config
from eegattn.logging_utils import get_logger

cfg = load_config()
log = get_logger("qc_all", cfg["paths"]["logs"])
out = Path("results/tables")
out.mkdir(parents=True, exist_ok=True)
non_scalp = cfg["preprocessing"]["non_scalp_channels"]

rows = []
files = sorted(Path(cfg["paths"]["raw"]).glob("sub-*/eeg/*_eeg.set"))
for i, path in enumerate(files, 1):
    name = path.name[: -len("_eeg.set")]
    raw = mne.io.read_raw_eeglab(path, preload=True, verbose="error")
    fs = raw.info["sfreq"]
    raw.filter(1.0, 40.0, picks="all", verbose="error")

    task = np.zeros(raw.n_times, dtype=bool)
    for onset, label in zip(raw.annotations.onset, raw.annotations.description):
        if label.endswith(("_tone", "_bar")):
            task[int(onset * fs): int((onset + 1) * fs)] = True

    data = raw.get_data()[:, task] * 1e6  # uV
    scalp_names = [c for c in raw.ch_names if c not in non_scalp]
    scalp = data[[raw.ch_names.index(c) for c in scalp_names]]
    sd = scalp.std(axis=1)
    average_ref = scalp - scalp.mean(axis=0, keepdims=True)
    avg_sd = average_ref.std(axis=1)

    log_sd = np.log(avg_sd + 1e-12)
    mad = np.median(np.abs(log_sd - np.median(log_sd)))
    z = (log_sd - np.median(log_sd)) / (1.4826 * mad)
    flagged = [c for c, zi, s in zip(scalp_names, z, sd) if abs(zi) > 3.5 or s < 0.5]

    # Do the eye channels follow the frontal pole? (|correlation|, 1-40 Hz)
    fp1 = data[raw.ch_names.index("Fp1")]
    eye = {c: abs(np.corrcoef(data[raw.ch_names.index(c)], fp1)[0, 1])
           for c in ("REye", "LEye")}

    rows.append({
        "recording": name,
        "task_minutes": round(task.sum() / fs / 60, 1),
        "median_sd_uv": round(float(np.median(sd)), 1),
        "median_sd_avgref_uv": round(float(np.median(avg_sd)), 1),
        "n_flagged": len(flagged),
        "flagged": " ".join(flagged),
        "corr_REye_Fp1": round(float(eye["REye"]), 2),
        "corr_LEye_Fp1": round(float(eye["LEye"]), 2),
    })
    log.info("[%d/%d] %s done", i, len(files), name)

qc = pd.DataFrame(rows)
qc.to_csv(out / "qc_recordings.csv", index=False)
numbers = qc.select_dtypes("number")
print("\nrecordings:", len(qc))
print(numbers.describe().loc[["min", "50%", "max"]].round(2).T.to_string())
print("\nrecordings with more than 6 flagged channels:", int((qc["n_flagged"] > 6).sum()))
print("\nmost often flagged channels:")
print(qc["flagged"].str.split().explode().value_counts().head(8).to_string())
odd = qc[(qc["median_sd_uv"] > 50) | (qc["median_sd_uv"] < 5) | (qc["n_flagged"] > 6)]
print("\nrecordings to look at:")
print(odd[["recording", "median_sd_uv", "median_sd_avgref_uv", "n_flagged"]].to_string(index=False)
      if len(odd) else "none")
