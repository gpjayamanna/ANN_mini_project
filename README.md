# Heart Disease Classification with a Multilayer Perceptron

## Project overview

This project trains and evaluates a feed-forward multilayer perceptron (MLP) to classify heart disease using the Cleveland subset of the UCI Heart Disease dataset. It compares preprocessing with and without standardization, evaluates several network architectures, and saves metrics, data summaries, and plots.

This is an educational machine-learning project, not a medical diagnostic tool.

## Repository contents

- `heart_disease_project.py`: data preparation, model experiments, evaluation, and output generation.
- `outputs/`: generated result tables and plots.

## Dataset

The script downloads UCI Machine Learning Repository dataset ID 45 (`Heart Disease`) using `ucimlrepo`. The Cleveland subset contains 303 records, 13 input features, and a target.

The original target is converted to a binary label:

- `0`: no heart disease
- `1`: heart disease present (original target values 1–4)

The script requires an internet connection to fetch the dataset.

## Method

- Split the data into stratified training, validation, and test sets (70% / 15% / 15%), using random seed `42`.
- Impute numeric features with their median and categorical features with their most frequent value.
- Cap numeric outliers using 1.5 × IQR bounds fitted within the preprocessing pipeline.
- One-hot encode categorical features and compare numeric-feature standardization on versus off.
- Train MLP models with ReLU activation and the Adam solver. Compare 8, 16, 32, 64, and 128 neurons in one hidden layer, plus a two-layer 64 → 32 model.
- Select the architecture using validation accuracy, refit it on the combined training and validation sets, and evaluate it on the test set.

## Requirements

Python 3.9 or later is recommended. Install the required packages with:

```bash
pip install ucimlrepo pandas numpy scikit-learn matplotlib seaborn
```

## Run

From the project directory:

```bash
python heart_disease_project.py
```

The script downloads the dataset, prints the selected architecture and test metrics, and creates or updates the `outputs/` directory.

## Results

In the current saved run, the selected configuration was a single hidden layer with 32 neurons. Its test-set metrics were:

| Metric | Score |
| --- | ---: |
| Accuracy | 0.8913 |
| Precision | 0.8333 |
| Recall | 0.9524 |
| F1 score | 0.8889 |

These scores are specific to this run and split; rerunning the script may produce different results if the downloaded dataset or software versions change.

## Generated outputs

The script saves the following files under `outputs/`:

| File | Contents |
| --- | --- |
| `data_quality.csv` | Feature data types and missing-value counts and percentages |
| `original_class_distribution.csv` | Counts for the original target classes |
| `binary_class_distribution.csv` | Counts for the binary target classes |
| `numerical_summary.csv` | Descriptive statistics for numeric features |
| `numerical_boxplots.png` | Boxplots of numeric features |
| `standardization_comparison.csv` | Train, validation, and test metrics with and without standardization |
| `architecture_comparison.csv` | Metrics for each tested MLP architecture |
| `architecture_comparison.png` | Train, validation, and test accuracy by architecture |
| `final_test_metrics.csv` | Test metrics for the selected final model |
| `final_metrics_summary.csv` | Final accuracy, precision, recall, and F1 in a compact format |
| `final_confusion_matrix.png` | Confusion matrix for the final test-set evaluation |

## Limitations

The dataset is small and uses a particular historical patient cohort, so results may not generalize to other populations or clinical settings. The binary target combines all original disease-positive classes. Model metrics should be interpreted as an academic experiment, not evidence of clinical effectiveness.

## Reference

UCI Machine Learning Repository, Heart Disease dataset (ID 45).
DOI: [10.24432/C52P4X](https://doi.org/10.24432/C52P4X)
