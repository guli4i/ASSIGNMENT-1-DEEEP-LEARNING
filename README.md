
# Leakage-Free Intrusion Detection on CIC-IDS2017

Deep Learning in Cybersecurity — Assignment 1  
Astana IT University | CS-2428
Students: Madina Abylkalykova, Gulnara Mukhametkarimova

## Project Overview

This project investigates binary network intrusion detection
and the impact of data leakage on model evaluation.

We compare Logistic Regression, Gradient Boosting and a
PyTorch Multilayer Perceptron (MLP) using the CIC-IDS2017 dataset.

## Team Contributions

| Student | Responsibilities |
|---|---|
| Gulnara Mukhametkarimova | Tasks 1, 2 and 6 |
| Madina Abylkalykova| Tasks 3, 4 and 5 |

## Repository Structure

| File | Description |
|---|---|
| `01 task_data_audit.py` | Dataset audit and quality analysis |
| `02 task_clean_splits.py` | Cleaning, preprocessing and leakage-free splitting |
| `03_baseline_models.py` | Logistic Regression and Gradient Boosting |
| `04_mlp_model.py` | PyTorch MLP training and validation |
| `05_evaluation.py` | Model comparison and error analysis |
| `06_leakage.py` | Naive pipeline and leakage experiment |

## Dataset

- Dataset: CIC-IDS2017
- Original samples: 2,830,743
- Original numerical features: 78
- Cleaned samples: 2,498,105
- Preprocessed features: 75
- Classification: BENIGN (0), ATTACK (1)

Source: https://www.unb.ca/cic/datasets/ids-2017.html

Download `MachineLearningCSV.zip` from the official source.

MD5 checksum:
`4f83860afbf29cac8163854095bf6cf7`

The original dataset is not included in this repository.

## Data Splitting

| Split | Samples | Proportion |
|---|---:|---:|
| Training | 1,748,673 | 70% |
| Validation | 374,716 | 15% |
| Test | 374,716 | 15% |

Feature-hash overlap between all clean partitions: 0.

## Clean Test Results

| Model | PR-AUC | F1 | Precision | Recall | FPR |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.961252 | 0.888346 | 0.828142 | 0.957990 | 0.040772 |
| Gradient Boosting | 0.999328 | 0.997404 | 0.997819 | 0.996989 | 0.000447 |
| MLP | 0.996220 | 0.965392 | 0.959552 | 0.971304 | 0.008397 |

Gradient Boosting achieved the highest validation PR-AUC
and the strongest overall clean test performance.

## Leakage Experiment

| Metric | Clean | Naive |
|---|---:|---:|
| PR-AUC | 0.999328 | 0.999341 |
| F1 | 0.997404 | 0.996990 |
| FPR | 0.000447 | 0.000895 |
| Exact test copies in training | 0 | 59,077 |

The naive pipeline contained 13.913% exact duplicate
exposure. Its PR-AUC increased slightly, while its
false-positive rate nearly doubled.

## Environment

- Google Colab CPU runtime
- Python 3.13.18
- pandas 2.2.3
- NumPy 2.4.6
- scikit-learn 1.6.1
- PyTorch 2.14.1+cpu
- Random seed: 42
- MLP seeds: 42, 123, 2026

The three MLP training runs took approximately 30 minutes
in total. Total notebook runtime depends on available
hardware and preprocessing time.

## Reproducibility

1. Download and verify the original dataset.
2. Place the ZIP archive in Google Drive:

   `MyDrive/DLC_Assignment_1/MachineLearningCSV.zip`

3. Open the final executed notebook in Google Colab.
4. Run Tasks 1–5 sequentially in the same runtime.
5. Set the Task 6 results path to the saved clean results
   directory, or use the original executed reference notebook
   with the corrected notebook's fallback.
6. Save the generated results and split manifest.

The Python files are sequential Colab source exports
and are not independent standalone scripts.

## Conclusion

Removing duplicates before splitting and fitting
preprocessing exclusively on training data are essential
for reliable intrusion detection evaluation.

## Academic Disclosure

AI-assisted development and debugging are documented
in the accompanying report, Appendix B.
