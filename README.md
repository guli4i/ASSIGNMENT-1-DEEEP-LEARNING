# Leakage-Free Intrusion Detection on CIC-IDS2017

Deep Learning in Cybersecurity — Assignment 1  
Astana IT University | CS-2428

Students: Madina Abylkalykova, Gulnara Mukhametkarimova

## Project Overview

This project compares Logistic Regression, Gradient Boosting
and a PyTorch MLP for binary intrusion detection.
It also evaluates the impact of data leakage.

## Team Contributions

| Student | Tasks |
|---|---|
| Gulnara Mukhametkarimova | 1, 2, 6 |
| Madina Abylkalykova | 3, 4, 5 |

## Repository Structure

| File | Description |
|---|---|
| DLC_A1_Complete_Colab_(1).ipynb | Complete notebook |
| tasks/01_data_audit.py | Dataset audit |
| tasks/02_clean_splits.py | Cleaning and splitting |
| tasks/03_baseline_models.py | Classical baselines |
| tasks/04_mlp_model.py | MLP training |
| tasks/05_evaluation.py | Model evaluation |
| tasks/06_leakage.py | Leakage experiment |
| results/ | Results and plots |
| splits/manifest.csv.gz | Split manifest |
| requirements.txt | Dependencies |

GitHub: https://github.com/guli4i/ASSIGNMENT-1-DEEEP-LEARNING

## Dataset

- Original flows: 2,830,743
- Numeric features: 78
- Cleaned flows: 2,498,105
- Preprocessed features: 75
- BENIGN = 0, ATTACK = 1

Source: https://www.unb.ca/cic/datasets/ids-2017.html

Expected MD5:
`4f83860afbf29cac8163854095bf6cf7`

## Google Drive Paths

Place both files in Google Drive:

- `MyDrive/DLC_Assignment_1/MachineLearningCSV.zip`
- `MyDrive/DLC_Assignment_1/MachineLearningCSV.md5`

## Run in Google Colab

1. Open `DLC_A1_Complete_Colab_(1).ipynb`.
2. Connect to a CPU runtime.
3. Mount Google Drive.
4. Run Tasks 1–6 from top to bottom in one Colab session.
5. Save the executed notebook and generated results.

Task 6 uses the clean results from Task 5 in the same run.

Results are saved under:
`MyDrive/DLC_Assignment_1/Results_<timestamp>/`

Task 6 outputs are saved in the `task6/` subfolder.

The Python files in `tasks/` are notebook source exports.
Use the complete notebook to reproduce the experiment.

## Data Splits

| Split | Rows |
|---|---:|
| Train | 1,748,673 |
| Validation | 374,716 |
| Test | 374,716 |

Random seed: 42.

Feature-hash overlap is zero across all clean splits.

## Clean Test Results

| Model | PR-AUC | F1 | Precision | Recall | FPR |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.961252 | 0.888346 | 0.828142 | 0.957990 | 0.040772 |
| Gradient Boosting | 0.999328 | 0.997404 | 0.997819 | 0.996989 | 0.000447 |
| MLP | 0.996186 | 0.964444 | 0.962719 | 0.966176 | 0.007673 |

Gradient Boosting achieved the highest validation PR-AUC.

## Leakage Experiment

| Metric | Clean | Naive |
|---|---:|---:|
| PR-AUC | 0.999328 | 0.999341 |
| F1 | 0.997404 | 0.996990 |
| FPR | 0.000447 | 0.000895 |
| Exact test copies in training | 0 | 59,077 |

The naive pipeline retained duplicates and fitted preprocessing
on all data. Its PR-AUC increased slightly and FPR nearly doubled.

## Environment and Runtime

- Google Colab CPU
- Python 3.13.18
- pandas 2.2.3
- NumPy 2.4.6
- scikit-learn 1.6.1
- PyTorch 2.14.1+cpu
- MLP seeds: 42, 123, 2026

Approximately 61 minutes for the three MLP runs.

Allow around 1.5–2 hours for the complete run, including
preparation and Task 6. This is a planning estimate.
Actual runtime depends on available resources.

## Academic Disclosure

AI assistance and individual contributions are documented
in Appendix B of the report.
