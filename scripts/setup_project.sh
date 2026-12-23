#!/usr/bin/env bash
# Step 3.1: create the project skeleton. Safe to rerun: existing files are kept.
set -euo pipefail
cd "${1:-/home/mohityadav001/Documents/Projects/EEG/eeg-attention}"

mkdir -p configs notebooks scripts tests research reports results/{figures,tables,logs} \
         data/{raw,derivatives,processed}

for pkg in "" /data /preprocessing /features /models /evaluation /statistics /visualization; do
    mkdir -p "src/eegattn$pkg"
    touch "src/eegattn$pkg/__init__.py"
done

# write FILE  (content from stdin; skips files that already exist)
write() {
    if [ -e "$1" ]; then echo "kept     $1"; cat > /dev/null; else cat > "$1"; echo "created  $1"; fi
}

write pyproject.toml <<'TOML'
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "eegattn"
version = "0.1.0"
description = "Cross-participant decoding of intermodal selective attention from EEG"
requires-python = ">=3.10"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
TOML

write requirements.txt <<'REQ'
numpy
scipy
pandas
matplotlib
seaborn
scikit-learn
mne
mne-bids
pyriemann
statsmodels
pymatreader
pyyaml
pytest
jupyterlab
REQ

write README.md <<'MD'
# EEG selective attention: cross-participant decoding

Dataset: OpenNeuro ds002893 v2.0.0 (CC0). Data is not stored in this repository.
Status: in development. No results yet.
MD

# A leading slash matters: a plain "data/" would also hide src/eegattn/data/
touch .gitignore
sed -i '/^data\/$/d' .gitignore
for line in "/data/" ".venv/" "__pycache__/" "*.egg-info/" ".ipynb_checkpoints/" ".pytest_cache/" "/results/logs/"; do
    grep -qxF "$line" .gitignore || echo "$line" >> .gitignore
done
echo "Skeleton ready in $(pwd)"
