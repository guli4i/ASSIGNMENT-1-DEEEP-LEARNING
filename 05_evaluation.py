# Task 5: Model evaluation and error analysis
#
# Code from the shared Colab notebook.
# Requires prepared data and trained models from Tasks 2–4.
###

# Task 5: select thresholds on the validation set

from sklearn.metrics import (
    precision_recall_curve,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score
)


def mlp_predict(model, data, batch_size=16384):

    model.eval()
    probabilities = []

    with torch.no_grad():
        for start in range(0, len(data), batch_size):

            batch = np.asarray(
                data[start:start + batch_size],
                dtype=np.float32
            )

            batch = torch.from_numpy(batch).to(device)

            batch_probabilities = torch.sigmoid(
                model(batch)
            ).cpu().numpy()

            probabilities.append(batch_probabilities)

    return np.concatenate(probabilities)


def select_threshold(y_true, probabilities):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-15)
    )

    best_index = np.argmax(f1_values)

    return float(thresholds[best_index])


validation_probabilities = {
    'Logistic Regression':
        logistic_final.predict_proba(X_val)[:, 1],

    'Gradient Boosting':
        tree_final.predict_proba(X_val)[:, 1],

    'MLP':
        mlp_predict(mlp_final, X_val_mlp)
}

thresholds = {}
validation_scores = {}

for name, probabilities in validation_probabilities.items():

    thresholds[name] = select_threshold(
        y_val,
        probabilities
    )

    validation_scores[name] = average_precision_score(
        y_val,
        probabilities
    )


validation_summary = pd.DataFrame({
    'Validation PR-AUC': validation_scores,
    'Selected threshold': thresholds
})

print('Thresholds selected using maximum validation F1:')
display(validation_summary)

best_model_name = max(
    validation_scores,
    key=validation_scores.get
)

print('Best model selected by validation PR-AUC:', best_model_name)
##

# Task 5: final evaluation on the untouched test set

X_test = np.load('data/X_test.npy', mmap_mode='r')
y_test = np.load('data/y_test.npy')

test_metadata = pd.read_csv('data/test.csv')

assert len(test_metadata) == len(y_test)
assert np.array_equal(
    test_metadata['target'].to_numpy(),
    y_test
)

models = {
    'Logistic Regression': logistic_final,
    'Gradient Boosting': tree_final,
    'MLP': mlp_final
}

training_times = {
    'Logistic Regression': logistic_train_time,
    'Gradient Boosting': tree_train_time,
    'MLP': mlp_train_time
}

test_probabilities = {}
test_predictions = {}
comparison_results = []

for name, model in models.items():

    start = time.perf_counter()

    if name == 'MLP':
        probabilities = mlp_predict(model, X_test)
    else:
        probabilities = model.predict_proba(X_test)[:, 1]

    inference_time = time.perf_counter() - start

    predictions = probabilities >= thresholds[name]

    test_probabilities[name] = probabilities
    test_predictions[name] = predictions

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    comparison_results.append({
        'Model': name,
        'PR-AUC': average_precision_score(
            y_test, probabilities
        ),
        'F1': f1_score(
            y_test, predictions, zero_division=0
        ),
        'Precision': precision_score(
            y_test, predictions, zero_division=0
        ),
        'Recall': recall_score(
            y_test, predictions, zero_division=0
        ),
        'FPR': fp / (fp + tn),
        'ROC-AUC': roc_auc_score(
            y_test, probabilities
        ),
        'Training time (s)': training_times[name],
        'Inference time per 10,000 flows (s)':
            inference_time / len(y_test) * 10000,
        'Threshold': thresholds[name]
    })


comparison_table = pd.DataFrame(
    comparison_results
).set_index('Model')

print('Final test results:')
display(comparison_table)

comparison_table.to_csv('results/model_comparison.csv')

print('Selected model:', best_model_name)
print('Device used:', device)
print('MLP parameters:', number_of_parameters)
##

# Task 5: confusion matrix and recall per attack label

best_predictions = test_predictions[best_model_name]

ConfusionMatrixDisplay.from_predictions(
    y_test,
    best_predictions,
    display_labels=['Benign', 'Attack'],
    values_format='d'
)

plt.title(f'Confusion matrix: {best_model_name}')
plt.tight_layout()
plt.savefig('results/confusion_matrix.png', dpi=150)
plt.show()


analysis_data = test_metadata.copy()

analysis_data['prediction'] = best_predictions.astype(int)
analysis_data['probability'] = test_probabilities[best_model_name]

attack_data = analysis_data[
    analysis_data['target'] == 1
]

attack_recall = attack_data.groupby(
    'attack',
    observed=True
).agg(
    total=('target', 'size'),
    detected=('prediction', 'sum')
)

attack_recall['recall'] = (
    attack_recall['detected'] / attack_recall['total']
)

# For rare attacks, report detected / total only
rare_attacks = attack_recall.index.str.contains(
    'Heartbleed|Sql Injection|Infiltration',
    case=False,
    regex=True
)

attack_recall.loc[rare_attacks, 'recall'] = np.nan

print('Detection by attack label:')
display(attack_recall)

attack_recall.to_csv('results/attack_recall.csv')

print(
    'For Heartbleed, SQL Injection and Infiltration, '
    'interpret detected / total only.'
)
##

# Task 5: inspect false positives and false negatives

analysis_data['error_type'] = 'Correct'

analysis_data.loc[
    (analysis_data['target'] == 0) &
    (analysis_data['prediction'] == 1),
    'error_type'
] = 'False positive'

analysis_data.loc[
    (analysis_data['target'] == 1) &
    (analysis_data['prediction'] == 0),
    'error_type'
] = 'False negative'


false_positives = analysis_data[
    analysis_data['error_type'] == 'False positive'
]

false_negatives = analysis_data[
    analysis_data['error_type'] == 'False negative'
]

print('False positives:', len(false_positives))
print('False negatives:', len(false_negatives))

# Take examples from both groups where available
selected_errors = pd.concat([
    false_positives.head(5),
    false_negatives.head(5),
    false_positives.iloc[5:10],
    false_negatives.iloc[5:10]
]).head(10)

print('Examples selected:', len(selected_errors))

display(
    selected_errors[
        [
            'source_row',
            'attack',
            'target',
            'prediction',
            'probability',
            'error_type'
        ]
    ]
)

print('\nAttack labels among false negatives:')
display(
    false_negatives['attack'].value_counts()
)

selected_errors.to_csv(
    'results/selected_errors.csv',
    index=False
)
###

