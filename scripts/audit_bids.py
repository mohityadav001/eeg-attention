"""Step 2.2: audit ds002893 metadata, channels and events. Reads only; never edits raw data."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/ds002893").expanduser()
OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)

event_files = sorted(ROOT.glob("sub-*/eeg/*_events.tsv"))
if not event_files:
    sys.exit(f"No event files found under {ROOT.resolve()}")

rows, rates, montages, frames = [], Counter(), Counter(), []
signal_ok = 0

for path in event_files:
    base = str(path)[: -len("_events.tsv")]
    name = Path(base).name
    subject = name.split("_")[0]
    # exists() is False for a git-annex pointer whose content was not downloaded
    signal_ok += sum(Path(base + ext).exists() for ext in ("_eeg.set", "_eeg.fdt"))

    fs = json.loads(Path(base + "_eeg.json").read_text())["SamplingFrequency"]
    rates[round(float(fs), 3)] += 1
    channels = pd.read_csv(base + "_channels.tsv", sep="\t")
    montages[tuple(zip(channels["name"], channels["type"]))] += 1

    ev = pd.read_csv(path, sep="\t")
    ev["subject"] = subject
    # Attention target according to the most recent spoken cue
    ev["cue_focus"] = ev["event_type"].map({"hear_word": "auditory", "look_word": "visual"}).ffill()
    frames.append(ev)
    rows.append({
        "recording": name,
        "events": len(ev),
        "onsets_sorted": bool(ev["onset"].is_monotonic_increasing),
        "max_sample_error": float(np.abs(ev["sample"] - ev["onset"] * fs).max()),
    })

rec = pd.DataFrame(rows)
rec.to_csv(OUT / "audit_recordings.csv", index=False)
ev = pd.concat(frames, ignore_index=True)

print("== 1. Files")
print("recordings:", len(rec), "| participants:", ev["subject"].nunique(),
      "| signal files present:", signal_ok)

print("\n== 2. Sampling rates (Hz: recordings)")
print(dict(rates))

print("\n== 3. Channels")
print("different montages:", len(montages))
print("channel types:", dict(Counter(t for _, t in next(iter(montages)))))

print("\n== 4. Timing")
print("all onsets sorted:", bool(rec["onsets_sorted"].all()),
      "| largest |sample - onset*fs|:", round(rec["max_sample_error"].max(), 2))

# Stimuli with an attention label (cues and button presses excluded)
stim = ev[ev["task_role"].isin(["frequent_stimulus", "infrequent_stimulus"])].copy()
stim["modality"] = np.where(stim["event_type"].str.endswith("tone"), "auditory", "visual")
expected = np.where(stim["modality"] == stim["focus_modality"], "attended", "unattended")

print("\n== 5. Label consistency")
print("labels contradicting focus_modality:", int((stim["attention_status"] != expected).sum()))
shift = stim[stim["condition"] == "shift_attention"]
print("shift stimuli contradicting last cue:", int((shift["focus_modality"] != shift["cue_focus"]).sum()))

print("\n== 6. Stimulus names against frequency")
print(pd.crosstab(stim["event_type"], stim["task_role"]))

print("\n== 7. Standards by condition")
std = stim[stim["task_role"] == "frequent_stimulus"]
counts = pd.crosstab([std["condition"], std["modality"]], std["attention_status"])
print(counts)

print("\n== 8. Focused standards left after button-press exclusion")
kept = []
for subject, group in ev.groupby("subject"):
    presses = group.loc[group["event_type"] == "button_press", "onset"].to_numpy()
    s = std[(std["subject"] == subject) & (std["condition"] != "shift_attention")]
    near = np.array([np.any((presses >= t - 0.5) & (presses <= t + 0.8)) for t in s["onset"]], dtype=bool)
    n = s[~near].groupby(["condition", "modality"]).size()
    n.name = subject
    kept.append(n)
kept = pd.concat(kept, axis=1).T.fillna(0).astype(int)
kept.to_csv(OUT / "audit_usable_standards.csv")
print("minimum per cell:")
print(kept.min().to_string())
print("participants below 100 in any cell:", int((kept.min(axis=1) < 100).sum()))

print("\n== 9. Demographics")
people = pd.read_csv(ROOT / "participants.tsv", sep="\t")
print("groups:", people["group"].value_counts().to_dict(), "| missing ages:", int(people["age"].isna().sum()))
