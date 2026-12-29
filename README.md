# Learning Subject-Invariant EEG Representations of Selective Audiovisual Attention

A cross-subject decoding study on a public EEG dataset: **can a model read, from a single trial of EEG, whether a person was attending to or ignoring a stimulus — and does that skill transfer to people the model has never seen?**

Short answer: yes, but modestly, and the generalizable signal is essentially linear. Decoding is far easier _within_ a person than _across_ people, and a supervised-contrastive network did **not** learn more transferable features than ordinary training. Every analysis choice was fixed before any decoding score was seen.

---

## Results at a glance

| Hypothesis / check | Question                                          | Result                                                     | Verdict                        |
| ------------------ | ------------------------------------------------- | ---------------------------------------------------------- | ------------------------------ |
| **H1**             | Does attention decode across unseen people?       | 0.566 balanced accuracy; permutation **p = 0.001**         | **supported**                  |
| **H2**             | Is within-person easier than across-person?       | within 0.642 vs cross 0.526 (matched size); **p = 0.0001** | **supported**                  |
| **H3**             | Does contrastive training beat ordinary training? | +0.001 gain; p = 0.49 (bar was 0.02)                       | **not supported**              |
| EOG control        | Is it brain activity, not eye movement?           | eyes-only 0.526 ≪ scalp 0.566                              | effect is **cortical**         |
| Subject probe      | Why is cross-person hard?                         | identity ≈ 10× chance vs attention ≈ 1.1× chance           | strong **subject fingerprint** |

Chance = 0.5 (balanced, 2-class). Primary set = 42 of 49 participants (7 excluded for excess bad channels). A linear logistic regression (0.566) and EEGNet (0.572) tie — the shared-across-people signal is simple.

_(Figures live in [`results/figures/`](results/figures): the grand-average attention ERP, the cluster permutation map, the within-vs-cross comparison, the contrastive-vs-baseline comparison, the EOG control, and the subject-identity probe.)_

---

## Dataset

[OpenNeuro **ds002893**](https://openneuro.org/datasets/ds002893) — an audiovisual oddball task with attention cues (49 adults; 33 scalp EEG channels + mastoid + 2 EOG; 250 Hz). The **same physical standard stimulus** is compared attended vs ignored (a tone during an attend-tones block vs the identical tone during an attend-squares block), so any difference reflects attention, not the stimulus.

The data are **not** included in this repo. Download with [DataLad](https://www.datalad.org/) / git-annex:

```bash
datalad install https://github.com/OpenNeuroDatasets/ds002893.git data/raw/ds002893
cd data/raw/ds002893 && datalad get .
```

---

## Reproducing the analysis

```bash
# 1. environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e .

# 2. verify the dataset
python scripts/audit_bids.py
python scripts/check_signal_files.py

# 3. raw inspection / QC
python scripts/qc_all.py

# 4. preprocessing: bad channels -> ICA -> epochs
python scripts/preprocess_01.py all      # filter, find bad channels
python scripts/ica_02.py all             # remove eye components
python scripts/epoch_03.py all           # clean, flagged epochs

# 5. first look (exploratory)
python scripts/erp_04.py                 # grand-average attention ERP
python scripts/cluster_06.py             # cluster permutation test

# 6. decoding (confirmatory)
python scripts/decode_07.py              # H1 baseline (logistic regression)
python scripts/decode_perm_07b.py        # H1 permutation test (CPU, many cores)
python scripts/decode_within_08.py       # H2 within vs cross
python scripts/decode_eegnet_09.py       # H3 EEGNet baseline   (GPU)
python scripts/decode_contrastive_10.py  # H3 contrastive       (GPU)

# 7. controls
python scripts/decode_eog_11.py          # EOG-only control
python scripts/decode_identity_12.py     # subject-identity probe
```

Outputs are written to `data/derivatives/` (intermediate EEG), `results/tables/`(limited number of tables in this repository) and `results/figures/ `(limited number of figures in ica and epochs subfolder). Runs are reproducible (all randomness is seeded in `configs/experiment.yaml`).

**Hardware note.** Most steps run on a laptop in minutes. The H1 permutation test is CPU-bound and parallel — give it many cores (it does **not** use a GPU). The two EEGNet steps do benefit from a **GPU**.

---

## Repository layout

```
configs/experiment.yaml      every analysis choice (seeds, filters, thresholds, model settings)
src/eegattn/
  config.py, seeds.py, logging_utils.py
  preprocessing/             channels.py, ica.py, epochs.py
  evaluation/                cohort.py, decoding.py
  models/                    eegnet.py, training.py, contrastive.py
scripts/                     one script per phase step (run order above)
research/                    frozen analysis plan and decision logs (dated)
results/figures, results/tables
tests/                       unit tests for the error-prone helpers
```

---

## Method and rigor

- **Pre-registered in spirit.** The full analysis plan — contrast, hypotheses, models, validation, statistics, and every preprocessing choice — was frozen before any decoding. Each later change to the pipeline was judged against a rule written _in advance_ and recorded with its date and reasoning (`research/`).
- **No leakage.** Leave-one-subject-out everywhere; whole participants (and, within-subject, whole blocks) kept on one side of every split; hyperparameters tuned in an inner loop that never sees the test person.
- **Honest statistics.** Balanced accuracy; 1000-permutation null for H1; paired sign-flip tests for H2 and H3; a pre-set minimum useful effect (0.02) for H3.

## Limitations

- Modest effect size (single-trial, cross-subject is hard).
- A small ocular contribution to the **visual** modality (eyes-only 0.541; auditory is clean).
- One dataset — cross-dataset transfer untested (the candidate external set had incompatible labels).
- H3 tests one contrastive recipe; other invariance methods remain open.

---
