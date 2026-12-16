# SCBTC: position-aware and importance-guided abstractive text compression with T5

Code, results and figures for the revised manuscript

> L. Bhargavi and D. Ramesh, *Position-Aware and Importance-Guided Abstractive Text Compression with T5: A Controlled and Reproducible Evaluation* (revision submitted to Discover Computing).

Every number in the revised manuscript can be traced to a file in `results/`, and every file in `results/` was written by the notebook in `notebook/`.

## Contents

| Path | What it is |
|:--|:--|
| `notebook/SCBTC_Revision_Kaggle.ipynb` | The complete experiment: data selection, SCBTC model, training, test-set decoding, metrics, statistics, tables, figure data, examples and the human-evaluation sheet. This is the exact code of the last run. |
| `notebook/session_history/` | The notebook as it was run in each of the four Kaggle sessions (see "How the results were produced"). |
| `results/table_summary.csv` | Mean, SD over seeds and 95% bootstrap CI of every metric for every system (Tables 4, 5 and 7). |
| `results/table_significance.csv` | Paired bootstrap differences against T5-small, with 95% CI and p (Table 6). |
| `results/metrics_<dataset>_<system>.parquet` | Per-document scores of every system: ROUGE-1/2/L/Lsum (F1, precision, recall), BERTScore, SBERT cosine to reference and source, NLI consistency, output length and compression ratio. |
| `results/outputs_<dataset>/<system>.json` | Every generated output on the test set, with the latency measurement. |
| `results/training_logs.json` | Training loss and validation ROUGE-L of every run, selected epoch, run time (Fig. 2). |
| `results/per_seed_<dataset>.csv` | ROUGE of every individual seed. |
| `results/data_stats_<dataset>.json` | Split sizes and length statistics (Table 1). |
| `results/examples_<dataset>.json` | The five randomly drawn test examples per dataset (Table 8). |
| `results/human_eval_sheet_<dataset>.csv` | Blind rating sheet (50 documents per dataset). The key that maps items to systems is kept by the authors so that the sheet stays blind; it is available on request. |
| `results/config.json` | Every setting of the run and the software versions. |
| `data_ids/` | Row indices, into the Hugging Face splits, of every training, validation and test document used. |
| `figures/` | Fig. 1 (pipeline), Fig. 2 (validation curves) and Fig. 3 (CNN/DailyMail by article length). |
| `analysis/further_analysis.py` | Section 5.7 of the manuscript: per-document wins and losses, Gigaword by source length and at equal output length (Table 9), CNN/DailyMail by article length and use of the lead (Fig. 3). Reads only `results/`. |

## Systems and data

* **Systems trained here** (identical data, preprocessing, optimisation, model selection and decoding): T5-small; SCBTC (T5-small + position + importance); SCBTC −Pos; SCBTC −Imp.
* **Scored here**: zero-shot T5-small, Lead, and the published `google/pegasus-gigaword` checkpoint.
* **Gigaword**: `SalmanFaroz/gigaword` (Parquet copy of the standard release); 20,000 training pairs, 500 validation pairs, the standard 1,951-pair test set, of which 20 pairs with a source of three words or fewer or a one-word reference are dropped (1,931 scored).
* **CNN/DailyMail 3.0.0**: `abisee/cnn_dailymail`; 10,000 training, 200 validation and a fixed 1,000-article test subset.
* Indices in `data_ids/` are drawn with `numpy.random.RandomState(42).permutation(N)[:n]`, sorted, before the length filter.

## How the results were produced

The budget was about 4 GPU hours on Kaggle, so the work ran in four sessions. Each session resumes from the previous one's output, so nothing was trained twice.

| Session | Hardware | Notebook | What it did |
|:--|:--|:--|:--|
| 1 | NVIDIA T4 | `session_history/1_gpu_training_session.ipynb` | Trained all 12 Gigaword models (4 variants × 3 seeds) and 5 CNN/DailyMail models; stopped on purpose when the GPU time ran out. |
| 2 | 4-core CPU | `session_history/2_cpu_eval_session1.ipynb` | Gigaword test outputs and all Gigaword metrics; first CNN/DailyMail outputs. |
| 3 | 4-core CPU | `session_history/3_cpu_eval_session2.ipynb` | Remaining CNN/DailyMail outputs; first CNN/DailyMail metrics. |
| 4 | 4-core CPU | `session_history/4_cpu_eval_session3.ipynb` (= `SCBTC_Revision_Kaggle.ipynb`) | Remaining CNN/DailyMail metrics (NLI on a fixed 200-article subset), tables, figures and examples. |

Later versions only changed scheduling (stage order, time margins, CPU settings). Model code, data selection, training settings and metric code are the same in all four, apart from the CNN/DailyMail NLI subset added in session 4. Not run within the budget: BART-base fine-tuning, the CNN/DailyMail −Imp ablation, and scoring the published BART-large-CNN and PEGASUS-CNN checkpoints. The paper quotes the scores their authors reported.

## How to reproduce

1. Open `notebook/SCBTC_Revision_Kaggle.ipynb` on Kaggle. Turn **Internet** on. Choose **GPU T4** to train, or **None** (CPU) to evaluate saved models.
2. **Save & Run All.** The notebook installs its dependencies (`requirements.txt`), downloads the data, and resumes from any earlier output of this notebook that you add as an input.
3. When a session prints `SESSION STOPPED ON PURPOSE`, make a new version, add the previous version's output as an input, and run it again.
4. The final cell writes `scbtc_revision_results.zip`, which has the same layout as `results/`.

`MODE = "FAST"` (default) is the configuration of the paper. `MODE = "FULL"` is the larger design (3 seeds on both datasets, BART-base, published CNN/DailyMail checkpoints; about 15 GPU hours).

## Main results (from `results/table_summary.csv` and `results/table_significance.csv`)

| Dataset | System | ROUGE-1 | ROUGE-2 | ROUGE-L (Lsum for CNN/DM) | NLI consistency |
|:--|:--|--:|--:|--:|--:|
| Gigaword | T5-small (3 seeds) | 33.83 | 15.14 | 31.34 | 0.946 |
| Gigaword | SCBTC (3 seeds) | 33.28 | 14.77 | 30.53 | 0.967 |
| CNN/DailyMail | T5-small (2 seeds) | 41.54 | 18.94 | 38.64 | – |
| CNN/DailyMail | SCBTC (2 seeds) | 39.25 | 16.62 | 36.33 | – |

SCBTC does not improve ROUGE over an identically trained T5-small. See the manuscript, Sections 5 and 6, for the full analysis and its limitations. The NLI score is not reported for CNN/DailyMail because it failed a check case on long inputs (Section 5.3).

## Earlier code

`../Text_summarization_small.ipynb`, in the repository root, is the notebook of the original submission (plain T5-small on a 5,000-pair Gigaword sample). Its ROUGE values were averaged only over test pairs with ROUGE-1 > 0.5. The revised manuscript explains this and replaces those results.
