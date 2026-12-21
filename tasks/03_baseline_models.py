# Task 3: Classical baselines
#
# This file contains code from the shared Colab notebook.
# it uses the prepared arrays and variables from those tasks.
# -
# -
# Task 3: prepare data for the baseline models
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

# Load the prepared arrays from the current Colab session
X_train = np.load('data/X_train.npy', mmap_mode='r')
y_train = np.load('data/y_train.npy')

X_val = np.load('data/X_validation.npy', mmap_mode='r')
y_val = np.load('data/y_validation.npy')

print('Training data:', X_train.shape)
print('Validation data:', X_val.shape)
print('Training labels:', len(y_train))
print('Validation labels:', len(y_val))
##

# Select a stratified sample from the training set for tuning
SEED = 42
sample_size = 200_000

sample_indices, _ = train_test_split(
    np.arange(len(y_train)),
    train_size=sample_size,
    stratify=y_train,
    random_state=SEED
)

X_sample = np.asarray(X_train[sample_indices])
y_sample = y_train[sample_indices]

print('Tuning sample:', X_sample.shape)
print('Full training set:', X_train.shape)
print('Attack proportion in sample:', round(y_sample.mean(), 4))
print('Attack proportion in full train:', round(y_train.mean(), 4))
##

# Task 3: Logistic Regression hyperparameter search
logistic_results = []

for C in [0.1, 1.0, 10.0]:
    start = time.perf_counter()

    model = LogisticRegression(
        C=C,
        class_weight='balanced',
        solver='lbfgs',
        max_iter=500,
        random_state=SEED
    )

    # Train on the training sample
    model.fit(X_sample, y_sample)

    # Evaluate on the validation set
    val_probabilities = model.predict_proba(X_val)[:, 1]
    val_pr_auc = average_precision_score(
        y_val,
        val_probabilities
    )

    elapsed = time.perf_counter() - start

    logistic_results.append({
        'C': C,
        'Validation PR-AUC': val_pr_auc,
        'Time (seconds)': elapsed,
        'Iterations': model.n_iter_[0]
    })

logistic_table = pd.DataFrame(logistic_results)

print('Logistic Regression: validation results')
display(logistic_table)

best_C = logistic_table.loc[
    logistic_table['Validation PR-AUC'].idxmax(),
    'C'
]

print('Best C:', best_C)
##

# Task 3: Gradient Boosting hyperparameter search

tree_results = []

for leaves in [15, 31]:
    start = time.perf_counter()

    tree = HistGradientBoostingClassifier(
        max_leaf_nodes=leaves,
        max_iter=40,
        learning_rate=0.15,
        early_stopping=False,
        random_state=SEED
    )

    # Train on the same sample used for Logistic Regression
    tree.fit(X_sample, y_sample)

    # Evaluate on the same validation set
    val_probabilities = tree.predict_proba(X_val)[:, 1]

    val_pr_auc = average_precision_score(
        y_val,
        val_probabilities
    )

    elapsed = time.perf_counter() - start

    tree_results.append({
        'Max leaf nodes': leaves,
        'Validation PR-AUC': val_pr_auc,
        'Time (seconds)': elapsed
    })

tree_table = pd.DataFrame(tree_results)

print('Gradient Boosting: validation results')
display(tree_table)

best_leaves = int(
    tree_table.loc[
        tree_table['Validation PR-AUC'].idxmax(),
        'Max leaf nodes'
    ]
)

print('Best max_leaf_nodes:', best_leaves)
##

# Final Logistic Regression trained on the full training set

import joblib
import gc

start = time.perf_counter()

logistic_final = LogisticRegression(
    C=float(best_C),
    class_weight='balanced',
    solver='lbfgs',
    max_iter=500,
    random_state=SEED
)

logistic_final.fit(X_train, y_train)

logistic_train_time = time.perf_counter() - start

print('Logistic Regression trained on full training set')
print('Training rows:', len(y_train))
print('Selected C:', best_C)
print('Iterations:', logistic_final.n_iter_[0])
print('Training time:', round(logistic_train_time, 2), 'seconds')

joblib.dump(logistic_final, 'data/logistic_final.joblib')
##

# Final Gradient Boosting model trained on the full training set

start = time.perf_counter()

tree_final = HistGradientBoostingClassifier(
    max_leaf_nodes=best_leaves,
    max_iter=40,
    learning_rate=0.15,
    early_stopping=False,
    random_state=SEED
)

tree_final.fit(X_train, y_train)

tree_train_time = time.perf_counter() - start

print('Gradient Boosting trained on full training set')
print('Training rows:', len(y_train))
print('Selected max_leaf_nodes:', best_leaves)
print('Training time:', round(tree_train_time, 2), 'seconds')

joblib.dump(tree_final, 'data/tree_final.joblib')
