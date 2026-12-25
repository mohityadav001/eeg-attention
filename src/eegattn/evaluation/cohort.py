"""Who is in the primary set: few enough bad channels and enough usable standards."""
import json
from pathlib import Path

import pandas as pd


def primary_subjects(cfg):
    preproc = Path(cfg["paths"]["derivatives"]) / "preproc"
    tables = Path("results/tables/epochs")
    keep, dropped = [], {}
    # draw from participants that were actually epoched, not every preproc folder
    for table in sorted(tables.glob("sub-*_epochs.tsv")):
        subject = table.name[len("sub-"):-len("_epochs.tsv")]
        bads = json.loads((preproc / f"sub-{subject}" / f"sub-{subject}_bad_channels.json").read_text())
        meta = pd.read_csv(table, sep="\t")
        focused = meta[meta["condition"].isin(cfg["contrast"]["train_conditions"]) & meta["usable"]
                       & meta["event_type"].isin(cfg["contrast"]["standards"].values())]
        cells = focused.groupby(["event_type", "attention_status"]).size()
        min_cell = int(cells.min()) if len(cells) else 0
        reasons = []
        if len(bads) > cfg["exclusion"]["max_bad_scalp_channels"]:
            reasons.append(f"{len(bads)} bad channels")
        if min_cell < cfg["exclusion"]["min_standards_per_cell"]:
            reasons.append(f"{min_cell} standards in smallest cell")
        (keep.append(subject) if not reasons else dropped.update({subject: "; ".join(reasons)}))
    return keep, dropped
