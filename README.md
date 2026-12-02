# Epoch selection in LOSO evaluation of micro-expression recognition models

Code, per-epoch test predictions and analysis scripts for the paper

> P. Božić, E. Dumić, "On the Reproducibility of Deep Learning Models for Facial
> Micro-Expression Recognition," INFOTEH-JAHORINA 2027 (submitted).

We re-run the public training code of **HTNet** (Wang et al., 2024) and **STSTNet**
(Liong et al., 2019) with single-database leave-one-subject-out (LOSO) evaluation on SAMM,
CASME II and SMIC, five random seeds each, and store the logits of the held-out subject
after **every** epoch. All epoch-selection rules are then computed from the stored logits,
without retraining.

## Main result (UF1, mean ± std over 5 seeds)

| Model | Epoch-selection rule | SAMM | CASME II | SMIC |
|---|---|---|---|---|
| HTNet | Final epoch (800) | 0.478 ± 0.047 | 0.808 ± 0.022 | 0.589 ± 0.030 |
| HTNet | Best single epoch on test ‡ | 0.557 ± 0.023 | 0.832 ± 0.016 | 0.626 ± 0.011 |
| HTNet | Best epoch per fold on test ‡ (public HTNet code) | 0.793 ± 0.023 | 0.927 ± 0.018 | 0.770 ± 0.013 |
| STSTNet | Final epoch (800) (public STSTNet code) | 0.430 ± 0.054 | 0.799 ± 0.039 | 0.604 ± 0.052 |
| STSTNet | Best single epoch on test ‡ | 0.436 ± 0.056 | 0.804 ± 0.042 | 0.613 ± 0.044 |
| STSTNet | Best epoch per fold on test ‡ | 0.583 ± 0.042 | 0.850 ± 0.036 | 0.692 ± 0.019 |

‡ selection uses test labels. Full tables (UAR, accuracy, other rules) are in
`results/*/_analiza/sazetak.md`; per-seed values are in `po_sjemenu.csv`.

## Contents

```
code/
  loso_seedovi.py      training: LOSO per database, several seeds, logits saved for every epoch
  analiza_seedovi.py   analysis: all epoch-selection rules, mean ± std, curves, figure
  loso_htnet.py        data loading helpers (HTNet region mosaic), seeding
  mer_eval.py          pooled UF1 / UAR over LOSO folds
results/
  htnet/<database>/seed<NN>/<subject>.npz
  ststnet/<database>/seed<NN>/<subject>.npz
  */_analiza/          summary tables, per-seed CSV, per-epoch UF1/UAR curves, figure
```

Each `.npz` holds, for one LOSO fold: `logiti` (epochs × test samples × 3 classes),
`istina` (labels), `imena` (sample names), `gubitak_treniranja` (training loss per epoch),
`sjeme` (seed) and `n_train`. Identifiers and comments in the code are in Croatian
(`sjeme` = seed, `sudionik` = subject, `zavrsna` = final, `najbolja` = best).

## Data

**No dataset files are included.** The experiments use the preprocessed optical-flow
inputs distributed with the official HTNet repository
(https://github.com/wangzhifengharrison/HTNet). SAMM, CASME II and SMIC are available
from their owners under their own licence agreements.

## Reproducing

1. Clone the HTNet repository into `code/repozitoriji/HTNet` (it provides `Model.py`,
   `combined_3_class2_for_optical_flow.csv` and `datasets/`).
2. Install PyTorch, NumPy, pandas, OpenCV, einops and facenet-pytorch
   (see `requirements.txt` of the HTNet repository).
3. Run

```bash
python loso_seedovi.py --datasets samm casme2 smic                   # HTNet, ~18 h on an RTX 5070 Laptop GPU
python loso_seedovi.py --model ststnet --datasets samm casme2 smic   # STSTNet, ~15 min
python analiza_seedovi.py
python analiza_seedovi.py --model ststnet
```

Interrupted runs resume with the same command. The analysis can be re-run on the provided
`results/` without any training (pass `--out ../results/htnet` or
`--model ststnet --out ../results/ststnet`).

GPU computation is not bit-wise deterministic, so repeated runs with the same seed give
close but not identical numbers; this is why results are reported over five seeds.

## Training settings

Taken unchanged from the public PyTorch scripts of both models: Adam, learning rate 5e-5,
unweighted cross-entropy, 800 epochs, batch size 256 (larger than every training set, so
one optimizer step per epoch). HTNet configuration `block_repeats=(2, 2, 10)`. For HTNet
the full-batch gradient is accumulated in chunks of 64 samples (identical gradient, since
HTNet has no batch normalization and zero dropout); STSTNet is trained with a single
full-batch pass.
