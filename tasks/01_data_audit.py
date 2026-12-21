# Colab source export | Task 1 of 6
# Shared notebook state required. Run the complete notebook in order.

# %%
from google.colab import drive
from pathlib import Path
import os, shutil, time
drive.mount('/content/drive')
root = Path('/content/drive/MyDrive')
dataset_path = root / 'DLC_Assignment_1' / 'MachineLearningCSV.zip'
if not dataset_path.is_file():
    matches = list(root.rglob('MachineLearningCSV*.zip'))
    assert len(matches) == 1, f'Проверь путь dataset_path. Найдено: {matches}'
    dataset_path = matches[0]
run_id = time.strftime('%Y%m%d_%H%M%S')
local = Path('/content/DLC_A1') / run_id
local.mkdir(parents=True, exist_ok=True)
os.chdir(local)
out = root / 'DLC_Assignment_1' / ('Results_' + run_id)
print('Input:', dataset_path)
print('Output:', out)

# %%
from pathlib import Path
import hashlib, zipfile, gc, re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
import joblib
SEED=42
np.random.seed(SEED)
for folder in ['results','splits','data']: Path(folder).mkdir(exist_ok=True)
archive=Path('data/MachineLearningCSV.zip')
shutil.copyfile(dataset_path,archive)
with archive.open('rb') as f:
    digest=hashlib.file_digest(f,'md5').hexdigest()
    md5_path = dataset_path.with_name('MachineLearningCSV.md5')

if md5_path.exists():
    expected = re.search(
        r'\b[0-9a-fA-F]{32}\b',
        md5_path.read_text(errors='replace')
    )
    assert expected is not None
    assert digest.lower() == expected.group(0).lower()
    print('Official MD5 file matches archive')
else:
    print('Official MD5 file not found; hard-coded check is used')
assert digest=='4f83860afbf29cac8163854095bf6cf7'
print('MD5',digest)
import sklearn,sys
versions=f'Python {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__} | sklearn {sklearn.__version__}'
print(versions)
Path('results/versions.txt').write_text(versions)
def backup():
    for folder in ['results','splits']:
        shutil.copytree(folder,out/folder,dirs_exist_ok=True)
    print('Saved:',out)

# %%
def load_flows():
    frames=[]
    with zipfile.ZipFile(archive) as z:
        files=sorted(n for n in z.namelist() if n.endswith('.csv'))
        assert len(files)==8
        for name in files:
            with z.open(name) as stream:
                part=pd.read_csv(stream,encoding='cp1252',dtype={' Label':'category',**{i:'float32' for i in range(78)}})
            part.columns=part.columns.str.strip()
            assert part.shape[1]==79 and part.columns[-1]=='Label'
            part['source']=Path(name).name
            part['day']=Path(name).name.split('-')[0]
            print(len(part),Path(name).name)
            frames.append(part)
    result=pd.concat(frames,ignore_index=True)
    for col in ['Label','source','day']: result[col]=result[col].astype('category')
    return result
df=load_flows()
features=list(df.columns[:78])
assert all(df[c].dtype==np.float32 for c in features)
assert df.Label.notna().all()
print(len(df),'rows;',len(features),'features')
df.to_pickle('data/raw.pkl')
print('Shape:',df.shape)

# %%
counts=pd.crosstab(df.Label,df.day).reindex(columns=['Monday','Tuesday','Wednesday','Thursday','Friday'])
print(counts.to_string())
counts.to_csv('results/day_labels.csv')
print('Non-ASCII labels:',[ascii(s) for s in df.Label.cat.categories if not s.isascii()])

# %%
def vector_id(frame,cols):
    # Same column order and float32 dtype throughout. Canonicalize signed zeros.
    for col in cols:
        a=frame[col].to_numpy()
        if np.any(np.signbit(a) & (a==0)): frame.loc[a==0,col]=0.
    return pd.util.hash_pandas_object(frame[cols],index=False)
def repeats(ids,labels):
    pairs=pd.DataFrame({'id':ids,'label':labels})
    extra=pairs.duplicated()
    mixed=pairs.loc[~extra,'id']
    conflicts=mixed[mixed.duplicated(keep=False)].unique()
    return extra,ids.isin(conflicts),len(conflicts)
raw_id=vector_id(df,features)
extra,mixed,nconf=repeats(raw_id,df.Label)
print('Redundant copies:',extra.sum(),'| conflicting vectors:',nconf,'| rows in these groups:',mixed.sum())

# %%
def column_audit(frame,cols):
    rows=[]; seen={}
    for col in cols:
        a=frame[col].to_numpy()
        key=hashlib.sha256(a.tobytes()).digest()
        twin=seen.setdefault(key,col)
        rows.append([col,np.isnan(a).sum(),np.isinf(a).sum(),(a<0).sum(),
                     frame[col].nunique(dropna=False)==1,twin if twin!=col else ''])
    return pd.DataFrame(rows,columns=['feature','NaN','Inf','negative','constant','copy_of']).set_index('feature')
stats=column_audit(df,features)
stats.to_csv('results/columns.csv')
print(stats[stats.any(axis=1)].to_string())

# %%
groups=df.groupby(['day','Label'],observed=True).indices
records=[]
for (day,label),idx in groups.items():
    audit=column_audit(df.iloc[idx],features)
    audit['day']=day; audit['label']=label
    audit['rows']=len(idx); audit['extra_copies']=extra.iloc[idx].sum()
    audit['conflicting_rows']=mixed.iloc[idx].sum()
    audit['conflict_vectors']=raw_id.iloc[idx][mixed.iloc[idx]].nunique()
    records.append(audit)
pd.concat(records).to_csv('results/by_day_label_feature.csv')
print(len(records),'observed day/label combinations audited')

# %%
summary=pd.DataFrame([
    ['Rows',len(df),'Use all eight sessions'],
    ['Features',len(features),'Exclude metadata'],
    ['Extra copies',extra.sum(),'Deduplicate before splitting'],
    ['Conflicting vectors',nconf,'Exclude ambiguous groups'],
    ['NaN',stats.NaN.sum(),'Train median'],
    ['Infinity',stats.Inf.sum(),'Mark missing'],
    ['Negative entries',stats.negative.sum(),'Mark invalid measurements missing'],
    ['Constant columns',stats.constant.sum(),'Fit variance filter on train'],
    ['Repeated columns',stats.copy_of.ne('').sum(),'Keep first occurrence'],
    ['Broken label names',sum(not s.isascii() for s in df.Label.cat.categories),'Normalize Web Attack separators']
],columns=['Finding','Count','Decision'])
print(summary.to_string(index=False))
summary.to_csv('results/audit.csv',index=False)
