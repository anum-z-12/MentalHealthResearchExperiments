# Mental Health Research Experiments

Leakage-aware, reliability-explicit experiments for **multimodal depression screening** and **contextual-factor analysis of mental-health text**, built around the **DAIC-WOZ**, **E-DAIC**, and **CAMS** datasets.

This repository holds the experimentation code, resumable Colab notebooks, and dataset-preparation pipelines behind an ongoing PhD research project on leakage-controlled, externally validated depression-screening models. It supports two linked lines of work:

- **Study 1 — Reliability-aware multimodal fusion**: participant-level, leakage-controlled depression classification and PHQ-8 regression from DAIC-WOZ text, audio, and visual behaviour, with non-overlapping external validation on E-DAIC.
- **Study 2 — CAMS contextual augmentation**: whether annotation-defined contextual factors from the CAMS corpus (reported reasons such as relationship issues, jobs/career, or medication) improve or explain multimodal depression predictions when transferred into the DAIC/E-DAIC pipeline.

> **Disclaimer**: Everything in this repository is a research screening tool. It does not produce a clinical diagnosis and does not establish the true cause of a person's depression. CAMS outputs should be described as "contextual factors" or "reported reasons," never as verified causes.

## Contents

| File | Description |
|---|---|
| `DAIC_Dataset_Preprocessing_and_Feature_Aggregation.ipynb` | Colab notebook that downloads/organizes the DAIC-WOZ transcripts and COVAREP/eGeMAPS/OpenFace feature files on Google Drive and builds the participant inventory used by the later experiments. |
| `EDAIC_Dataset_Preprocessing_and_Feature_Aggregation.ipynb` | Same preparation pipeline for the Extended DAIC (E-DAIC) corpus, which is used throughout as a held-out, non-overlapping **external** validation set. |
| `Multimodal_Depression_Experiment_Package.zip` | Self-contained, resumable pipeline for **Study 1**: text/audio/visual feature extraction, unimodal baselines, early/late fusion, the reliability-aware temporal multi-task model, calibration, robustness, explainability, subgroup analysis, and autonomous E-DAIC external evaluation. Includes a runnable Colab notebook (`Multimodal_Depression_Experiments.ipynb`), an importable `depression_pipeline` package, and an auto-generated manuscript draft. |
| `DAIC_EDAIC_Updated_Experiments.ipynb` | A later, executed run of the DAIC/E-DAIC multimodal pipeline (participant inventory, label integration, text/audio/visual modelling, calibration, explainability, and final internal-results table) reflecting pipeline updates made after the first run. |
| `CAMS_Experiment_Package.zip` | Self-contained, resumable pipeline for the standalone **CAMS** contextual-factor classification study: duplicate-controlled folds, classical and transformer baselines (RoBERTa, MentalRoBERTa, MentalBERT, Longformer), calibration, robustness, explainability, CAMS/SDCNL source-shift testing, and optional transfer to DAIC/E-DAIC. Includes an importable `cams_pipeline` package and a runnable notebook (`notebooks/CAMS_Experiments.ipynb`). |
| `CAMS_DAIC_WOZ_Integration_Pipeline.ipynb` | An early exploratory notebook prototyping the transfer of a CAMS encoder into the DAIC-WOZ pipeline, superseded by the complete study below. |
| `CAMS_DAIC_Complete_Study.zip` | The **combined, final pipeline behind the manuscript**: integrates CAMS and DAIC-WOZ/E-DAIC into one 36-phase, resumable study, and runs the required contribution experiments **A–F** described below. Includes the importable `cams_daic_study` package, unit tests, and a runnable Colab notebook. |
| `CAMS_DAIC_Complete_Experiments.ipynb` | The executed version of that notebook (with run outputs) — the end-to-end run log tying Study 1 and Study 2 together, through audits, both studies' experiments, calibration/robustness/explainability, external validation, and the final auto-generated Word report. |
| `LICENSE` | MIT License. |

Each `.zip` package is self-contained (its own code, config, tests, docs, and notebook) and can be unzipped and run independently in Google Colab.

## Datasets

| Dataset | Role | Modalities | Access |
|---|---|---|---|
| **DAIC-WOZ** | Primary (internal) training/evaluation corpus | Clinical-interview transcripts (participant + interviewer), audio (COVAREP/eGeMAPS-style features), visual behaviour (OpenFace/CLNF action units, gaze, pose), binary depression label, PHQ-8 score | Requires a signed Data Use Agreement with USC Institute for Creative Technologies ([dcapswoz.ict.usc.edu](http://dcapswoz.ict.usc.edu/)) |
| **E-DAIC** | Non-overlapping **external** validation corpus | Same modality structure as DAIC-WOZ, autonomous (agent-driven) interviews | Same USC ICT Data Use Agreement as above |
| **CAMS** | Contextual-factor source corpus | Reddit posts and re-annotated SDCNL posts, labelled with six causal categories: *no reason, bias or abuse, jobs and career, medication, relationship, alienation* | Public dataset introduced in Garg et al., *"CAMS: An Annotated Corpus for Causal Analysis of Mental Health Issues in Social Media Posts"*, LREC 2022 ([paper](https://aclanthology.org/2022.lrec-1.686/), [data/code](https://github.com/drmuskangarg/CAMS)) |

None of the raw datasets are redistributed in this repository — DAIC-WOZ and E-DAIC require independent approval from USC ICT, and CAMS should be obtained from the original authors' repository linked above. Each pipeline's `config.example.json` is where you point to your own local copies (see **Running the pipelines** below).

## Required contribution experiments (A–F)

The combined study (`CAMS_DAIC_Complete_Study.zip`) runs six core conditions to isolate what CAMS contextual augmentation contributes, holding the DAIC/E-DAIC folds identical across all of them:

| Condition | Description |
|---|---|
| **A** | DAIC participant-text baseline, no CAMS. |
| **B** | CAMS transformer encoder, pre-trained on CAMS, transferred and fine-tuned on DAIC. |
| **C** | DAIC text model with the six CAMS contextual-category probabilities injected as additional features. |
| **D** | A shared text encoder with three heads (CAMS category, depression, PHQ-8), trained with strict alternating CAMS/DAIC batches — rows from the two corpora are never concatenated. |
| **E** | Full multimodal fusion: text, audio, visual, reliability gating, and CAMS, together. |
| **F** | Matched architecture to E, with CAMS removed, as the ablation control. |

## Methodology highlights

- **Participant-level splitting only** — all cross-validation folds are grouped by participant ID, never by utterance or row, to prevent identity leakage.
- **Interviewer-language leakage diagnostics** and **acoustic speaker-identity leakage probes**, run before any model is trained on a split.
- **Duplicate-controlled CAMS folds** — exact and near-duplicate text grouping before splitting, so near-identical posts never appear on both sides of a fold.
- **Non-overlapping, autonomous E-DAIC external validation** — a held-out corpus never touched during model selection.
- **Calibration and discrimination reported together**: ROC-AUC, PR-AUC, macro-F1, balanced accuracy, MCC, Brier score, and Expected Calibration Error (ECE), rather than threshold-dependent accuracy alone.
- **Formal statistical comparison**: participant-level paired bootstrap confidence intervals, exact McNemar tests, Wilcoxon signed-rank tests (for PHQ-8 errors), and Holm correction for multiple comparisons.
- **Missing-modality and subgroup robustness checks**, plus explanation-fidelity testing (not just presentation-only saliency).
- **No fabricated results** — phases that cannot run without the real, licensed datasets or without GPU/model access are left as validated, tested code paths rather than invented numbers.

## Running the pipelines

Each package is designed to run in **Google Colab** against datasets stored on **Google Drive**, with automatic checkpointing so long runs survive a disconnect.

1. Download and unzip the relevant package (e.g. `CAMS_DAIC_Complete_Study.zip`) into your Google Drive.
2. In a Colab notebook:
   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Copy `config.example.json`, edit the dataset paths (`cams_path`, `daic_root`, `edaic_root`, `daic_labels_root`, `edaic_labels_root`, `output_root`, etc.) to point at your own licensed data, and save it alongside the package.
5. List the available phases:
   ```bash
   python run_experiments.py --list-phases
   ```
6. Run the audit phases first, then proceed incrementally — any already-completed phase is skipped automatically on rerun:
   ```bash
   python run_experiments.py --config config.example.json --stop-after 07_cams_nested
   python run_experiments.py --config config.example.json --start-at 08_cams_sentence_embeddings
   ```
   Run a single phase, or force a rerun of one, with `--phase <name>` / `--phase <name> --force`.

Expected compute ranges vary hugely by phase — environment/audit phases take under a minute, while full transformer fine-tuning phases (CAMS transformers, Longformer, the CAMS→DAIC encoder transfer, and the alternating multi-task model) are budgeted at several hours to over a day on CPU, and roughly 1–18 hours on a single modern GPU. Full phase-by-phase estimates are in each package's `docs/execution_times.csv` / `docs/*_Execution_Times.md`.

### Validating a package without real data

Each package ships `pytest` unit tests (model forward passes, gate normalization, strict CAMS/DAIC alternation, leakage guards, and a synthetic end-to-end CPU run) that do not require the licensed datasets:

```bash
pytest -q
```

Passing tests reduce implementation risk but cannot guarantee every external dataset layout is identical — always inspect the first audit phases' outputs before committing to a long training run.

## Outputs

Every pipeline writes to a persistent `output_root` on Drive, organized as:

- `checkpoints/` — per-phase completion status and runtime.
- `failures/` — full tracebacks for any failed phase.
- `splits/` — the frozen, leakage-safe folds (plus the external E-DAIC participant IDs).
- `features/` — static and fixed-length temporal feature tables.
- `models/` — resumable model checkpoints (`latest.pt`, `best.pt`, or the latest Hugging Face `checkpoint-*`).
- `predictions/` — out-of-fold predictions.
- `tables/` and `figures/` — the integrated result tables and publication-ready figures.
- `reports/` — an automatically generated Word report with methodology, results, statistics, runtime, and limitations sections.

## Citation

The manuscript built on this code is currently in preparation / under review. If you use this repository before a formal citation is available, please reference it by its GitHub URL and author. If you use the underlying datasets, please cite them directly:

- DAIC-WOZ / E-DAIC: Gratch, J., et al. (2014). *The Distress Analysis Interview Corpus of human and computer interviews.* LREC. (See the [USC ICT DAIC-WOZ page](http://dcapswoz.ict.usc.edu/) for the current citation and data use terms.)
- CAMS: Garg, M., et al. (2022). *CAMS: An Annotated Corpus for Causal Analysis of Mental Health Issues in Social Media Posts.* LREC. [ACL Anthology](https://aclanthology.org/2022.lrec-1.686/)

## Authors

- **Anum Zehra** — PhD researcher, Department of Computer Science, FAST National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad, Pakistan.
- **Dr. Omer Beg** — Supervisor, Department of Computer Science, FAST-NUCES.

## License

Released under the [MIT License](LICENSE).
