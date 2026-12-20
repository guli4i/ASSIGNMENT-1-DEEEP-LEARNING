# Colab source export | Task 2 of 6

# %%
keep=stats.index[stats.copy_of.eq('')].tolist()
assert 'Fwd Header Length.1' not in keep
df['attack']=df.Label.cat.rename_categories(lambda s:re.sub(r'^Web Attack.*? (Brute Force|Sql Injection|XSS)$',r'Web Attack - \1',s))
assert all(s.isascii() for s in df.attack.cat.categories)
df['target']=df.attack.ne('BENIGN').astype('int8')
for c in keep:
    a=df[c].to_numpy()
    df.loc[(a<0)|~np.isfinite(a),c]=np.nan
ids=vector_id(df,keep)
copies,ambiguous,k=repeats(ids,df.attack)
eligible=df.index[~(copies|ambiguous)].to_numpy()
assert ids.loc[eligible].is_unique
print('Before:',len(df),'| columns retained:',len(keep))
print('Conflicting groups:',k,'| removed rows:',ambiguous.sum())
print('Extra copies outside conflicts:',(copies & ~ambiguous).sum(),'| after:',len(eligible))

# %%
# Stratify on detailed labels to preserve rare attack families.
def split(rows):
    tr,hold=train_test_split(rows,test_size=.30,stratify=df.attack.loc[rows],random_state=SEED)
    va,te=train_test_split(hold,test_size=.50,stratify=df.attack.loc[hold],random_state=SEED)
    return dict(train=tr,validation=va,test=te)
parts=split(eligible)
sizes=pd.DataFrame({s:df.attack.loc[i].value_counts() for s,i in parts.items()})
sizes.loc['Total']=sizes.sum()
print(sizes.to_string())
sizes.to_csv('results/split_counts.csv')
manifest=pd.concat([pd.DataFrame({'source_row':i,'split':s}) for s,i in parts.items()],ignore_index=True)
assert len(manifest)==len(eligible) and manifest.source_row.is_unique
manifest.to_csv('splits/manifest.csv.gz',index=False,compression={'method':'gzip','compresslevel':1,'mtime':0})

# %%
def overlap(h):
    pairs=[('train','validation'),('train','test'),('validation','test')]
    return [len(np.intersect1d(h[a],h[b])) for a,b in pairs]
checks=overlap({s:ids.loc[i].values for s,i in parts.items()})
print('Train–validation / train–test / validation–test:',checks)
assert checks==[0,0,0]

# %%
# Build local arrays for Tasks 3–5. Do not load a pickle from another person.
prep=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),VarianceThreshold(),StandardScaler())
def matrix(i):
    return df.take(i)[keep].to_numpy(dtype='float64')
def save_part(name,x):
    assert np.isfinite(x).all()
    np.save('data/X_'+name,x)
    meta=df.loc[parts[name],['Label','attack','target','source','day']]
    meta.to_csv('data/'+name+'.csv',index_label='source_row')
    np.save('data/y_'+name,meta.target.values)
    print(name,x.shape,'finite')
save_part('train',prep.fit_transform(matrix(parts['train'])))
for name in ['validation','test']:
    save_part(name,prep.transform(matrix(parts[name])))
joblib.dump(prep,'data/preprocessor.joblib')
Path('results/features.txt').write_text('\n'.join(prep.get_feature_names_out(keep)),encoding='utf8')
print(prep)

# %%
processed={}
for name in parts:
    x=np.load('data/X_'+name+'.npy',mmap_mode='r')
    processed[name]=pd.util.hash_pandas_object(pd.DataFrame(x),index=False).values
print('Post-transform overlap:',overlap(processed))
assert overlap(processed)==[0,0,0]

# %%
assert checks == overlap(processed) == [0,0,0]
backup()
del df, processed, x, raw_id, ids, copies, ambiguous, extra, mixed, groups, manifest
gc.collect()
print('Tasks 1 and 2 complete')
