# Task 6 — Leakage experiment

# %%
from pathlib import Path
import gc
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, precision_recall_curve,
    precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix)
from threadpoolctl import threadpool_limits
from IPython.display import display

# %%
# Prepare the clean reference from this run and release unused arrays.
from threadpoolctl import threadpool_limits
clean_scores = comparison_table.loc['Gradient Boosting'].copy()
clean_test_rows = len(y_test)
chosen_leaves = int(best_leaves)
params = dict(max_leaf_nodes=chosen_leaves, max_iter=40, learning_rate=0.15,
              early_stopping=False, random_state=SEED)
cols = stats.index[stats.copy_of.eq('')].tolist()
SAVE_DIR = out / 'task6'
SAVE_DIR.mkdir(parents=True, exist_ok=True)
clean_scores.to_frame('Clean').to_csv(SAVE_DIR / 'clean_reference.csv')
print('Clean reference: Task 5 from this notebook run')
print('Clean test rows:', clean_test_rows)
print('Tree settings:', params)
display(clean_scores.to_frame('Clean'))
for name in ['X_train_mlp','X_val_mlp','y_train_mlp','y_val_mlp','train_dataset',
             'val_dataset','val_loader','X_train','X_val','X_test','X_sample',
             'y_sample','analysis_data','test_metadata','attack_data','raw_data',
             'error_features','selected_errors','false_positives','false_negatives',
             'validation_probabilities','test_probabilities','test_predictions',
             'logistic_final','tree_final','mlp_final','model','tree']:
    globals().pop(name, None)
gc.collect()

# %%
# Verify and document settings used in both experiments.
assert chosen_leaves in (15, 31)
assert np.isfinite(clean_scores.to_numpy(dtype=float)).all()
assert 0 <= clean_scores['Threshold'] <= 1
print('Clean test observations:', clean_test_rows)
print('Non-redundant input columns:', len(cols))
print('Selected tree parameters:', params)
print('Clean result source: current Task 5 evaluation')

# %%
# Reload the original raw flows without deduplication for the naive experiment.
raw = pd.read_pickle('data/raw.pkl')
assert len(raw) > 0 and raw.Label.notna().all()
y = raw.Label.ne('BENIGN').to_numpy(dtype='int8')
tr, hold = train_test_split(np.arange(len(raw)), test_size=.30, random_state=SEED)
va, te = train_test_split(hold, test_size=.50, random_state=SEED)
print('Raw rows:', len(raw), '| naive train/validation/test:', len(tr), len(va), len(te))

# %%
def count_matching_rows(frame):
    hashes = pd.util.hash_pandas_object(frame,index=False)
    return int(hashes.iloc[te].isin(hashes.iloc[tr]).sum())

features_only = count_matching_rows(raw.iloc[:,:78])
exact = count_matching_rows(raw.iloc[:,:79])
print('Test rows with a training feature match:',features_only)
print('Test rows with a training feature + label match:',exact)
print('Naive test rows:',len(te))
print('Exact-match rate:',f'{exact/len(te):.3%}')

# %%
print('Retained non-redundant columns:',len(cols))
def global_transform(frame):
    # Deliberately fit each transform on the entire dataset.
    varying = [c for c in cols if frame[c].nunique(dropna=False)>1]
    missing_cols = [c for c in varying
                    if np.any((frame[c].to_numpy()<0)|~np.isfinite(frame[c].to_numpy()))]
    matrix = np.empty((len(frame),len(varying)+len(missing_cols)),dtype=np.float64,order='F')
    for j,c in enumerate(varying):
        a = frame[c].to_numpy(dtype=np.float64,copy=True)
        mask = (a<0)|~np.isfinite(a)
        if mask.any():
            a[mask] = np.nanmedian(np.where(mask,np.nan,a))
        matrix[:,j] = StandardScaler().fit_transform(a[:,None]).ravel()
    for j,c in enumerate(missing_cols,start=len(varying)):
        a = frame[c].to_numpy()
        mask = (a<0)|~np.isfinite(a)
        matrix[:,j] = StandardScaler().fit_transform(mask.astype(np.float64)[:,None]).ravel()
    return matrix

X = global_transform(raw)
del raw
gc.collect()
print('Naive feature matrix:',X.shape)
naive_model = HistGradientBoostingClassifier(**params)
with threadpool_limits(limits=4):
    start = time.perf_counter()
    naive_model.fit(X[tr],y[tr])
    fit_seconds = time.perf_counter()-start
    vp = naive_model.predict_proba(X[va])[:,1]
prec,rec,thr = precision_recall_curve(y[va],vp)
naive_cut = float(thr[np.argmax(2*prec[:-1]*rec[:-1]/(prec[:-1]+rec[:-1]+1e-15))])
print('Naive model fit complete. Validation F1 threshold:',naive_cut)

# %%
with threadpool_limits(limits=4):
    X_naive_test = X[te]
    start = time.perf_counter()
    probs = naive_model.predict_proba(X_naive_test)[:,1]
    elapsed = time.perf_counter()-start
actual = y[te]
pred = probs>=naive_cut
tn,fp,fn,tp = confusion_matrix(actual,pred,labels=[0,1]).ravel()
naive_scores = pd.Series({
    'PR-AUC':average_precision_score(actual,probs),
    'F1':f1_score(actual,pred,zero_division=0),
    'Precision':precision_score(actual,pred,zero_division=0),
    'Recall':recall_score(actual,pred,zero_division=0),
    'FPR':fp/(fp+tn),
    'ROC-AUC':roc_auc_score(actual,probs),
    'Training time (s)':fit_seconds,
    'Inference time per 10,000 flows (s)':elapsed/len(te)*10000,
    'Threshold':naive_cut
})
assert set(clean_scores.index)==set(naive_scores.index)
leakage = pd.DataFrame({'Clean':clean_scores, 'Naive':naive_scores})
leakage.loc['Test rows'] = [clean_test_rows,len(te)]
leakage.loc['Exact copies'] = [0,exact]
leakage.loc['Feature-only matches'] = [0,features_only]
leakage['Naive - clean'] = leakage.Naive - leakage.Clean
display(leakage)
print(leakage.to_string())
metric_names = ['PR-AUC','F1','Precision','Recall','FPR','ROC-AUC']
change = leakage.loc[metric_names,'Naive - clean']
print('Largest absolute metric change:',change.abs().idxmax())
print('Naive AP minus clean AP:',change['PR-AUC'])
print('Exact copy rate:',f'{exact/len(te):.3%}')
leakage.to_csv(SAVE_DIR/'leakage.csv')
pd.DataFrame([params]).to_csv(SAVE_DIR/'tree_settings.csv',index=False)
print('Saved to:',SAVE_DIR)
del X,X_naive_test
gc.collect()
