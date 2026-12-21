# Colab source export | Task 6 of 6

# %%
from sklearn.base import clone
from time import perf_counter
baseline = comparison.loc['Gradient boosting'].copy()
naive_model = clone(tree_model)
assert naive_model.max_leaf_nodes == best_leaves
print('Selected leaves:', best_leaves, 'Clean threshold:', baseline['Threshold'])
print('Clean test rows:', len(yte))
backup()
# Release memory before loading the raw data again.
del Xtr32, Xv32, train_ds, val_ds, val_loader, Xtr, Xv, Xte
gc.collect()

# %%
raw=pd.read_pickle('data/raw.pkl')
tr,hold=train_test_split(np.arange(len(raw)),test_size=.30,random_state=SEED)
va,te=train_test_split(hold,test_size=.50,random_state=SEED)
y=raw.Label.ne('BENIGN').to_numpy(dtype='int8')
cols=pd.read_csv('results/columns.csv').query('copy_of.isna()',engine='python').feature.tolist()
print('Raw rows:',len(raw),'| naive sizes:',len(tr),len(va),len(te))

# %%
def copies(frame):
    h=pd.util.hash_pandas_object(frame,index=False)
    return h.iloc[te].isin(h.iloc[tr]).sum()
features_only=copies(raw.iloc[:,:78])
exact=copies(raw.iloc[:,:79])
print('Matching features:',features_only)
print('Matching features + label:',exact,'of',len(te),'=',format(exact/len(te),'.3%'))

# %%
# Deliberately wrong: the scaler sees every row and no duplicates are removed.
# Fit one column at a time to limit memory. The same median, missing
# indicators, zero-variance rule and standardization apply to each column.
def global_transform(frame):
    varying=[c for c in cols if frame[c].nunique(dropna=False)>1]
    data=np.empty((len(frame),len(varying)),dtype='float64',order='F')
    indicators=[]
    for j,c in enumerate(varying):
        a=frame[c].to_numpy(dtype='float64',copy=True)
        mask=(a<0)|~np.isfinite(a)
        if mask.any():
            indicators.append(mask)
            a[mask]=np.nanmedian(np.where(mask,np.nan,a))
        data[:,j]=StandardScaler().fit_transform(a[:,None]).ravel()
    flags=StandardScaler().fit_transform(np.column_stack(indicators))
    return np.column_stack([data,flags])
X=global_transform(raw)
del raw
started = perf_counter()
naive_model.fit(X[tr],y[tr])
fit_seconds = perf_counter()-started
naive_cut = choose_threshold(y[va],naive_model.predict_proba(X[va])[:,1])
print('Leaves:', naive_model.max_leaf_nodes, 'Naive threshold:', naive_cut)

# %%
test_x = X[te]
started = perf_counter()
scores = naive_model.predict_proba(test_x)[:,1]
duration = perf_counter()-started
labels = y[te]
pred = scores >= naive_cut
tn,fp,fn,tp = confusion_matrix(labels,pred,labels=[0,1]).ravel()
naive_scores = pd.Series({
    'PR-AUC (AP)': average_precision_score(labels,scores),
    'F1': f1_score(labels,pred,zero_division=0),
    'Precision': precision_score(labels,pred,zero_division=0),
    'Recall': recall_score(labels,pred,zero_division=0),
    'FPR': fp/(fp+tn), 'ROC-AUC': roc_auc_score(labels,scores),
    'Train seconds': fit_seconds, 'Inference seconds / 10k': duration/len(te)*10000,
    'Threshold': naive_cut})
assert set(baseline.index)==set(naive_scores.index)
leakage = pd.DataFrame({'Clean':baseline, 'Naive':naive_scores})
leakage.loc['Test rows'] = [len(yte),len(te)]
leakage.loc['Exact copies'] = [0,exact]
leakage['Naive minus clean'] = leakage.Naive - leakage.Clean
display(leakage)
print('Largest absolute metric change:',leakage.iloc[:6,2].abs().idxmax())
leakage.to_csv('results/leakage.csv')
backup()
