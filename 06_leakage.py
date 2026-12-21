# Task 6 — Leakage experiment

# %%
from google.colab import drive
from pathlib import Path
import hashlib, zipfile, gc, time, sys, platform, shutil, json, re
from google.colab import files
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, precision_recall_curve,
    precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix)
from threadpoolctl import threadpool_limits
from IPython.display import display

if not Path('/content/drive/MyDrive').is_dir():
    drive.mount('/content/drive')
ROOT = Path('/content/drive/MyDrive/DLC_Assignment_1')
RESULTS_DIR = ROOT / 'Results_20261220_154244'
DATASET = ROOT / 'MachineLearningCSV.zip'
if not DATASET.is_file():
    matches = list(Path('/content/drive/MyDrive').rglob('MachineLearningCSV*.zip'))
    assert len(matches) == 1, 'Set DATASET to the verified original ZIP.'
    DATASET = matches[0]
required = ['model_comparison.csv','tree_search.csv','columns.csv',
            'split_counts.csv','versions.txt']
has_csv = all((RESULTS_DIR/'results'/n).is_file() for n in required)
ROOT.mkdir(parents=True,exist_ok=True)
SAVE_DIR = ROOT / ('Task6_' + time.strftime('%Y%m%d_%H%M%S'))
SAVE_DIR.mkdir(exist_ok=True)
SEED = 42
np.random.seed(SEED)
# Release large arrays left in memory by Tasks 1–5 if using the same session.
for n in ['X_train_mlp','X_val_mlp','y_train_mlp','y_val_mlp','train_dataset',
          'val_dataset','val_loader','X_train','X_val','X_test','X_sample',
          'y_sample','analysis_data','test_metadata','attack_data','raw_data',
          'error_features','selected_errors','false_positives','false_negatives']:
    globals().pop(n, None)
gc.collect()
print('Original results folder available:',has_csv)
print('Save folder:',SAVE_DIR)
if has_csv:
    clean_runtime = (RESULTS_DIR/'results/versions.txt').read_text().strip()
    print('Clean runtime:',clean_runtime)
new_runtime = f'Python {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__} | sklearn {sklearn.__version__} | {platform.machine()}'
print('Naive runtime:', new_runtime)
if has_csv and f'sklearn {sklearn.__version__}' not in clean_runtime:
    print('Warning: scikit-learn differs from the clean run; report the difference.')
print('CPU model; native thread pools limited to 4 for naive fit.')
(SAVE_DIR/'runtime.txt').write_text(new_runtime+'\nCPU; native thread pools limited to 4. Compare timing cautiously, especially across different runtimes.')


# %%
if has_csv:
    clean_table = pd.read_csv(RESULTS_DIR/'results/model_comparison.csv',index_col='Model')
    clean_scores = clean_table.loc['Gradient Boosting'].copy()
    tree_search = pd.read_csv(RESULTS_DIR/'results/tree_search.csv')
    chosen_leaves = int(tree_search.loc[tree_search['Validation PR-AUC'].idxmax(),'Max leaf nodes'])
    counts = pd.read_csv(RESULTS_DIR/'results/split_counts.csv',index_col=0)
    clean_test_rows = int(counts.loc['Total','test'])
    provenance = 'Original Task 5 CSV (full precision): '+str(RESULTS_DIR)
else:
    print('Upload the ORIGINAL executed Madina notebook: DLC_A1_Colab (1).ipynb')
    uploaded = files.upload()
    names = [n for n in uploaded if n.endswith('.ipynb')]
    assert len(names)==1, 'Upload one executed .ipynb file.'
    notebook_bytes = uploaded[names[0]]
    saved_nb = json.loads(notebook_bytes)
    outputs = []
    for cell in saved_nb['cells']:
        texts = []
        for output in cell.get('outputs',[]):
            val = output.get('text',output.get('data',{}).get('text/plain',''))
            texts.append(''.join(val))
        outputs.append('\n'.join(texts))
    result_text = '\n'.join(outputs)
    assert 'MD5 4f83860afbf29cac8163854095bf6cf7' in result_text, 'Dataset identity missing.'
    assert 'Post-transform overlap: [0, 0, 0]' in result_text, 'No verified clean overlap output.'
    # Read the table as printed by the completed final Task 5 cell.
    tables = [t for t in outputs if '=== FINAL MODEL COMPARISON ===' in t]
    assert tables, 'Original executed final comparison output not found.'
    row = re.search(r'^Gradient Boosting\s+([^\n]+)',tables[-1],re.M)
    assert row, 'Gradient Boosting row missing.'
    values = [float(x) for x in row.group(1).split()]
    metric_names = ['PR-AUC','F1','Precision','Recall','FPR','ROC-AUC',
                    'Training time (s)','Inference time per 10,000 flows (s)','Threshold']
    assert len(values)==len(metric_names), 'Unexpected comparison table layout.'
    clean_scores = pd.Series(values,index=metric_names,name='Gradient Boosting')
    leaves = re.search(r'Selected max_leaf_nodes:\s*(\d+)',result_text)
    sizes = re.search(r'^Total\s+(\d+)\s+(\d+)\s+(\d+)',result_text,re.M)
    retain = re.search(r'columns retained:\s*(\d+)',result_text)
    assert leaves and sizes and retain, 'Required model or data-preparation output missing.'
    chosen_leaves = int(leaves.group(1))
    clean_test_rows = int(sizes.group(3))
    expected_features = int(retain.group(1))
    provenance = ('Saved Task 5 notebook output (rounded as printed): '+names[0]
                  +' | SHA256 '+hashlib.sha256(notebook_bytes).hexdigest())
    print('Read the actual recorded output; full precision is available from the original CSV.')
params = dict(max_leaf_nodes=chosen_leaves,max_iter=40,learning_rate=0.15,
              early_stopping=False,random_state=SEED)
assert chosen_leaves in (15,31)
assert np.isfinite(clean_scores.to_numpy(dtype=float)).all()
assert 0<=clean_scores['Threshold']<=1
print('Clean provenance:',provenance)
print('Selected settings:',params)
print('Clean test rows:',clean_test_rows)
display(clean_scores.to_frame('Clean'))
(SAVE_DIR/'clean_provenance.txt').write_text(provenance)
clean_scores.to_frame('Clean').to_csv(SAVE_DIR/'clean_reference.csv')


# %%
# Verify the same archive as Tasks 1–2.
local_zip = Path('/content/MachineLearningCSV_task6.zip')
shutil.copyfile(DATASET, local_zip)
with local_zip.open('rb') as f:
    digest = hashlib.file_digest(f, 'md5').hexdigest()
assert digest == '4f83860afbf29cac8163854095bf6cf7'

# Same parse order and dtypes as Task 1.
frames = []
with zipfile.ZipFile(local_zip) as z:
    files = sorted(n for n in z.namelist() if n.endswith('.csv'))
    assert len(files) == 8
    for name in files:
        with z.open(name) as stream:
            part = pd.read_csv(stream, encoding='cp1252',
                dtype={' Label':'category', **{i:'float32' for i in range(78)}})
        part.columns = part.columns.str.strip()
        assert part.shape[1] == 79 and part.columns[-1] == 'Label'
        frames.append(part)
raw = pd.concat(frames,ignore_index=True)
raw['Label'] = raw['Label'].astype('category')
del frames, part
gc.collect()
assert len(raw) == 2830743 and raw.Label.notna().all()
y = raw.Label.ne('BENIGN').to_numpy(dtype='int8')
tr,hold = train_test_split(np.arange(len(raw)),test_size=.30,random_state=SEED)
va,te = train_test_split(hold,test_size=.50,random_state=SEED)
print('MD5:', digest)
print('Raw rows:',len(raw),'| naive train/validation/test:',len(tr),len(va),len(te))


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
if has_csv:
    audit_columns = pd.read_csv(RESULTS_DIR/'results/columns.csv')
    cols = audit_columns.loc[audit_columns.copy_of.isna(),'feature'].tolist()
else:
    # Reproduce the original Task 1 audit's column-identity rule, including
    # normalization of signed zero. Do not alter the raw rows used in the
    # duplicate experiment.
    seen = set()
    cols = []
    for c in raw.columns[:78]:
        arr = raw[c].to_numpy(copy=True)
        arr[arr==0] = 0.0
        signature = hashlib.sha256(arr.tobytes()).digest()
        if signature not in seen:
            cols.append(c)
            seen.add(signature)
    assert len(cols)==expected_features, 'Column audit did not reproduce the original run.'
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

