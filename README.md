<div align="center">

# EECR

## Equal-Exposure Complementary Ranking for Robust Incomplete Multimodal Sentiment Analysis

**Which words disappear can matter as much as how many disappear.**

<img src="image/figure_2.png" alt="EECR uses a shared multimodal predictor, complementary mask selection and cross-layout ranking." width="920">

EECR trains a single multimodal sentiment predictor to handle different missing positions at the same missing rate. It selects challenging text layouts under a fixed exposure constraint, then ranks positive and negative examples across those layouts. At inference, the model processes each observed clip once.

</div>

> **Core idea**
> Keep the amount of missing text and the available audio and video fixed. Change where the text is missing. Train on the hardest complementary pair while giving every active token the same exposure.

---

## 🧭 Overview

Consider a speaker who says *I really did not enjoy it*. Masking *really* and masking *not* each removes one word. Only the second mask hides the negation. An average missing rate cannot distinguish those cases. Selecting the two most difficult masks without constraints can also hide the same cue twice.

EECR addresses two questions. How can a model focus on difficult layouts without repeatedly hiding the same evidence? When the visible evidence changes, how can the model keep a positive utterance above a negative one?

## ✨ Highlights

- **Controlled layout selection.** Six views form three complementary pairs. Each pair exposes every active position exactly once.
- **Cross-layout supervision.** Four comparisons per positive–negative pair keep individual view scores in the ranking loss.
- **One inference path.** The auxiliary views, selection and ranking operate only during training.
- **Auditable results.** The [result archive](results/) includes per-rate and per-seed measurements alongside the aggregate tables.

---

## 🧠 Method at a Glance

### 1. Shared predictor

[The backbone](frame_collision.py) uses a BERT text representation for a sentiment prior. Each audio and visual stream computes an attention-weighted mean and standard deviation. A residual head combines those summaries, the text representation and the fraction of unknown tokens to correct the prior.

### 2. Hard-EE selects a complementary pair

For a sentence with $n$ content tokens and a mask budget $m$, the [layout generator](frame_advance_model.py) samples four disjoint groups of size $s=\lfloor\min(m,n-m)/2\rfloor$. It masks $m-2s$ additional positions in every view. The other inactive positions stay visible. The six choices of visible active groups form three pairs.

| Pair | First view | Second view |
|:---:|:---:|:---:|
| 1 | AB | CD |
| 2 | AC | BD |
| 3 | AD | BC |

Each pair has the same marginal exposure. Any additive loss contribution from individual groups therefore contributes the same pair average to all three choices. Hard-EE selects the largest pair-average point loss. The point loss combines smooth L1 regression with a polarity penalty.

### 3. CR ranks across layouts

For a positive utterance $i$ and negative utterance $j$, let $p_i^a$ and $p_j^b$ denote their selected predictions. [CR](clean.py) averages all four comparisons before averaging over opposite-polarity pairs.

$$
\mathcal{L}_{\mathrm{CR}}(i,j)=\frac14\sum_{a=1}^2\sum_{b=1}^2
\operatorname{softplus}(p_j^b-p_i^a).
$$

A mean score can conceal an ordering reversal in a single layout. Convexity makes the four-comparison loss at least as large as ranking the two mean scores. This does not guarantee correct absolute polarity. Zero labels are excluded from ranking, and CR contributes zero if the auxiliary batch has no opposite-polarity pair.

$$
\mathcal{L}=\mathcal{L}_{\mathrm{task}}+0.5\mathcal{L}_{\mathrm{Hard\text{-}EE}}+0.08\mathcal{L}_{\mathrm{CR}}.
$$

---

## 📊 Results

### Main comparison · CMU-MOSI and CMU-MOSEI

<img src="image/figure_3.png" width="100%" alt="Main comparison with nine baselines on MOSI and MOSEI">

[Full precision CSV](results/01_main/main.csv) · Training seed **1111**. Each metric is computed separately at ten missing rates from 0.0 to 0.9 and averaged with equal weight. The two Acc-2 and weighted F1 entries include zero labels first and exclude them second. With zeros included the threshold is ≥ 0. With zeros excluded it is > 0. Lower MAE is better.

| Dataset | Acc-7 ↑ | Acc-2 (nonzero) ↑ | F1 (nonzero) ↑ | MAE ↓ | Corr ↑ |
|---|---:|---:|---:|---:|---:|
| CMU-MOSI | 34.10 | 72.94 | 73.02 | 1.0310 | 0.5508 |
| CMU-MOSEI | 48.23 | 79.49 | 79.01 | 0.6402 | 0.6241 |

These are project reproductions under a shared evaluation protocol. TF-Mamba uses a portable implementation and TCMR-TPSC uses a reimplementation. External training repositories and pretrained weights are outside this release.

### Component ablation · three training seeds

<img src="image/figure_4.png" width="100%" alt="Four ablation settings on two datasets with means and sample standard deviations">

| Setting | CLI mode | Auxiliary selection | CR |
|---|---|---|:---:|
| Without both | ordinary | None | No |
| Without Hard-EE | top_cr | Two largest individual losses, unconstrained | Yes |
| Without CR | Hard | Hardest complementary pair | No |
| EECR | ee_cr | Hardest complementary pair | Yes |

[Per rate](results/02_ablation/per_rate.csv) · [Per seed](results/02_ablation/per_seed.csv) · [Mean and sample SD](results/02_ablation/table2.csv)

Training seeds are **1111, 2222 and 3333**. Evaluation masks stay fixed. Relative to ordinary training, EECR increases mean nonzero F1 by 0.96 points on MOSI and 1.22 on MOSEI. The unconstrained selector has higher mean MOSI correlation, and Hard-EE alone has slightly higher MOSEI Acc-7. The four rows test complete training recipes.

### Additional analyses

| Question | Evidence |
|---|---|
| Does the recipe work with Chinese text? | [CH-SIMS v2](results/03_chinese/summary.csv) uses separate supervised training with Chinese BERT. EECR reaches 78.65 nonzero F1 and 0.3391 MAE. This is not zero-shot transfer. |
| What changes when the mask moves? | [Matched positions and negation](results/04_position/) compare layouts under controlled budgets. |
| Does mask coupling matter? | [Independent masks](results/05_masks/independent.csv) preserve the text stream and resample the audio and visual mask streams independently. |
| Does EECR transfer to LNLN? | [All seeds and subsets](results/06_transfer/summary.csv) show improvements in all four three-seed averages on MOSEI and regressions on MOSI. |
| How do results vary with missing rate? | [Curves](results/07_curves/) report points, bands and paired differences. |

## ❄️ Inference Efficiency

All four configurations share the same predictor. Each clip needs one BERT pass and one audio–visual residual update. Six-view construction and ranking add training work but no learned inference parameters. Training time and inference cost should be reported separately.

---

## 🚀 Quick Start

### Inspect the archived results without a GPU

~~~bash
git clone https://github.com/YNWAcop/EECR.git
cd EECR
python verify.py
~~~

The verifier uses only the Python standard library. It reconstructs the ablation means and sample deviations from the 240 rate rows and checks the five shared metrics against both EECR main rows.

### Prepare the environment and inputs

Use Python 3.10 and a CUDA-capable PyTorch build for training. Install the appropriate Torch 2.7.1 wheel for your driver before installing the remaining dependencies.

~~~bash
python -m pip install -r requirements.txt
python check_method.py
~~~

Obtain the datasets under their respective terms and place the preprocessed MMSA files and local Hugging Face model directories as follows. Only load trusted pickle files. The loader uses memory mapping for large arrays.

~~~text
data/
├── data/mmsa/mosi/unaligned_50.pkl
├── data/mmsa/mosei/unaligned_50.pkl
├── models/bert-base-uncased/
└── chsims/
    ├── data/CHSIMSv2_official_unaligned.pkl
    └── pretrained/bert-base-chinese/
~~~

Set MSA_DATA_ROOT to override the outer data directory and CHSIMS_ROOT to override data/chsims. Each split needs id, text_bert, audio, vision, audio_lengths, vision_lengths and regression_labels. BERT inputs have shape N × 3 × L with token IDs, attention masks and segment IDs. Keep the original train, valid and test order. The local BERT folders need config.json, vocabulary and model weights.

### Train and evaluate one model

~~~bash
python train_table2.py mosi ee_cr 1111 runs/mosi/ee_cr/1111
python evaluate.py runs/mosi/ee_cr/1111
python evaluate.py runs/mosi/ee_cr/1111 --independent
~~~

Use mosei or simsv2 for the other datasets. The unified launcher adapts the frozen training scripts for local paths. It uses AdamW, learning rates 2e-5 for BERT and 4e-4 for other parameters, nominal batch size 24, four auxiliary utterances, up to 16 epochs and patience 4. The best checkpoint minimizes validation MAE at missing rate 0.5. Training writes best.pt, valid.json and valid.npz. Evaluation verifies the selected epoch and replays validation predictions before writing test.json and test.npz.

The default mask generator initializes each modality with seed 1111. This can correlate masks of equal shape. The independent evaluation writes separate files and leaves the default results intact. Text masking preserves CLS and SEP. Missing audio and visual frames are zeroed.

### Reproduce Table II in Bash

~~~bash
set -e
for ds in mosi mosei; do
  for mode in ordinary top_cr Hard ee_cr; do
    for seed in 1111 2222 3333; do
      out="runs/$ds/$mode/$seed"
      python train_table2.py "$ds" "$mode" "$seed" "$out"
      python evaluate.py "$out"
    done
  done
done
~~~

Use a fresh output directory for a changed configuration. The recorded CSVs come from the original runs. Hardware, library versions and preprocessing can affect reruns. The [original single-seed routine](original_train_1111.py) is retained for reference. Use the unified launcher for new runs.

### Supplementary code

- [Position probes](position.py) provide matched six-view batches, budget assertions and negation/control token selection. Pass 30, 50 or 70 to collect for the corresponding text percentage. Audio and vision use 50% missingness.
- [LNLN adapter](extras/lnln_eecr.py) expects the project LNLN wrapper with a sentiment_preds output. Initialize EECR(tr, seed) once and call its backward(net, rates) after the ordinary backward pass and before the optimizer step. The adapter alone is not a full LNLN trainer.
- [Protocol](frame_protocol.py) defines the mask bank and metrics. [Method checks](check_method.py) cover layout budgets, exposure, ranking gradients and the transfer objective.

---

## 📚 Citation

For now, please cite the [EECR repository](https://github.com/YNWAcop/EECR) and record the commit used for your experiments. Publication metadata will be added when available.

## 📬 Contact

For reproducibility questions, open a [GitHub issue](https://github.com/YNWAcop/EECR/issues) with the dataset, mode, seed, software versions and command. Please keep private data and model files out of issue reports.
