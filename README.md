# State Importance and Drift Feedback in Continual Learning of Recurrent Spiking Neural Networks for EEG

This repository contains the analysis code and key result artifacts accompanying
the paper *"State Importance and Drift Feedback in Continual Learning of
Recurrent Spiking Neural Networks for EEG: A Controlled Empirical Analysis"*.
The codebase implements a recurrent spiking neural network (RSNN) for EEG
classification and the two primary empirical tests reported in the paper:
(1) a state comparison based on a composite state-importance score derived
from single-neuron recurrent ablations — validated by readout masking
(Z = 16.2), linear probes, and joint recurrent ablation, and replicated across
5 independently trained models; and (2) a norm-matched feedback comparison of
closed-loop drift feedback against a norm-matched control over 20 adaptation
seeds. Cross-domain readout masking on SEED and Sleep-EDF and
directional/gating diagnostics are also included.

## Citation

Xiangyang Liu, Shunchang Su, Yongqiang Dai (Gansu Agricultural University).
*State Importance and Drift Feedback in Continual Learning of Recurrent
Spiking Neural Networks for EEG: A Controlled Empirical Analysis.*
Brain Sciences (MDPI), Manuscript ID brainsci-4794587.

```bibtex
@article{liu2026state,
  title   = {State Importance and Drift Feedback in Continual Learning of
             Recurrent Spiking Neural Networks for EEG: A Controlled Empirical
             Analysis},
  author  = {Liu, Xiangyang and Su, Shunchang and Dai, Yongqiang},
  journal = {Brain Sciences},
  year    = {2026},
  note    = {Manuscript ID brainsci-4794587}
}
```

## Repository layout

```
eeg_cl/               Core package
  models/rsnn.py      RSNN model (LIF neurons, surrogate gradients, TBPTT)
  state/              State recording, geometry, and contribution scoring
  continual/          Continual-learning scenarios, conflict/plasticity
                      mechanisms, diagnostics, and the trainer
  data/               Dataset integrations (CHB-MIT, SEED, Sleep-EDF),
                      preprocessing, windowing, spike encoding
experiments/          Experiment entry points (training, RC1 state analysis,
                      continual-learning mechanism evaluations)
scripts/              Batch/preprocessing/analysis/figure scripts
configs/default.yaml  Default configuration
paper_results/        Key paper-backing result artifacts (JSON/NPZ), plus the
                      champion checkpoint (paper_results/ordered_701515/)
tests/                Unit tests (synthetic data)
```

## Installation

Python 3.11 with PyTorch ≥ 2.1 (CUDA build recommended) is required.

```bash
# option A: conda environment
conda env create -f environment.yml
conda activate eeg-rsnn-cl

# option B: pip
pip install -r requirements.txt
```

Main dependencies: `torch>=2.1`, `mne`, `numpy`, `scipy`, `pandas`,
`scikit-learn`, `matplotlib`, `seaborn`, `tqdm`.

## Data preparation

The datasets are **not** distributed with this repository. Obtain them from
their sources:

- **CHB-MIT Scalp EEG Database** — PhysioNet:
  https://physionet.org/content/chbmit/1.0.0/
- **SEED** — SJTU BCMI (application required):
  https://bcmi.sjtu.edu.cn/home/seed/
- **Sleep-EDF Database Expanded** — PhysioNet:
  https://physionet.org/content/sleep-edfx/1.0.0/

By default the code expects the raw datasets under `data/raw/` (`chb-mit/`,
`SEED/`, `sleep-edf/`); override the root with the `EEG_CL_DATA_ROOT`
environment variable. Outputs are written to `outputs/` (override with
`EEG_CL_OUTPUT_ROOT`). Then run the preprocessing scripts:

```bash
python scripts/preprocess_chbmit.py --workers 10   # -> data/processed/chb-mit/
python scripts/preprocess_sleep.py                 # -> data/processed/sleep/
```

## Reproducing the paper

All commands are run from the repository root unless noted. Result artifacts
produced by these commands are written under `outputs/`; the artifacts behind
the reported numbers are shipped under `paper_results/` with the same relative
layout. To regenerate the figures directly from the shipped artifacts, copy or
symlink the contents of `paper_results/` into `outputs/` first.

| Paper item | Command | Expected output |
|---|---|---|
| Main model training (champion) | `python -X utf8 experiments/train_baseline.py --tag ordered_701515 --split ordered --val-ratio 0.15 --test-ratio 0.15 --pos-ratio 0.15 --epochs 40 --lr 0.0008` | `outputs/ordered_701515/` |
| Fig 1 k-fold evaluation | `python -X utf8 scripts/q1_batch.py --only e0` | `outputs/q1/e0_kfold.json` |
| Fig 1 per-fold ensemble | `python -X utf8 experiments/e0_ensemble.py` | `outputs/q1/e0_ensemble.json` |
| Composite state-importance score (single-neuron recurrent ablations) | `python -X utf8 experiments/state_rc1.py --run-dir outputs/ordered_701515` | `outputs/state_rc1/contrib_primary.npz` |
| Readout masking (Z = 16.2), linear probes, joint ablation | `python -X utf8 experiments/state_rc1_validate.py` | `outputs/state_rc1_validation/` |
| 5-model replication | `python -X utf8 experiments/rc1_multiseed.py --seeds 43 44 45 46` | `outputs/rc1_multiseed/` |
| Leave-one-out holdout (Z = 3.63) | `python -X utf8 scripts/decisive_v2.py` | `outputs/remediation_v2/decisive/selection_holdout.json` |
| Norm-matched feedback, 20 adaptation seeds | `python -X utf8 scripts/decisive_v1.py --seeds 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19` | `outputs/remediation_v2/decisive/matched_norm.json` |
| Protection-site (locus) discrimination | `python -X utf8 scripts/decisive_v4.py` | `outputs/remediation_v2/decisive/locus_discrimination.json` |
| Directional diagnostics (s_dir AUC 0.995) | `python -X utf8 scripts/stage1_d1.py` then `python -X utf8 scripts/stage1_d2.py` | `outputs/remediation_v2/decisive/stage1/{path_alignment,directional}.json` |
| Directional diagnostic, third model | `python -X utf8 scripts/stage2_model3.py` | `outputs/remediation_v2/decisive/stage2/direction_model3.json` |
| Gating diagnostics (closed loop) | `python -X utf8 scripts/stage1_d4a.py` | `outputs/remediation_v2/decisive/stage1/d4a_closedloop.json` |
| Gating at the anchorless operating point | `python -X utf8 scripts/stage2_d6.py` | `outputs/remediation_v2/decisive/stage2/d6_operating_point.json` |
| SEED cross-domain readout masking | `python -X utf8 experiments/seed_main.py`; replications: `python -X utf8 scripts/crossdomain_reps.py` | `outputs/seed_main/rc1.json`, `outputs/seed_main_rep{1..4}/rc1.json` |
| Sleep-EDF cross-domain readout masking | `python -X utf8 experiments/sleep_main.py`; multi-seed: `python -X utf8 scripts/q1c_sleep_multiseed.py` | `outputs/sleep_main/rc1.json`, `outputs/remediation_v2/q1_package/sleep_multiseed/` |
| Fig 1 generation | `python scripts/make_fig_kfold_v4.py` (run from `scripts/`) | `outputs/figures/fig_kfold.pdf` |
| Fig 3 generation | `python scripts/make_fig_sr_multi.py` (run from `scripts/`) | `outputs/figures/fig_sr.pdf` |

## Notes on scope

This repository releases the analysis code and the key result artifacts under
`paper_results/`; raw datasets must be obtained from their original sources as
described above. Supplementary analyses S1–S4 were produced by the same
pipeline components (batch runners under `scripts/`) with the protocols
described in the paper.

## License and attribution

This project is released under the MIT License (see `LICENSE`).
`eeg_cl/data/chbmit.py` is partially adapted from the EEG_Seizure_detection
project (BSD-3-Clause, Copyright (c) 2025, Ali Mehrabi); see the header of
that file for the attribution notice.
