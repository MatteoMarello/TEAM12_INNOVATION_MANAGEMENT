from pathlib import Path
import hashlib, json, re, unicodedata, os, platform
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
ID='docdb_family_id'; TITLE='appln_title'; ABSTRACT='appln_abstract'; LABEL='final_policy_label'
CLASSES=np.array(['CORE','ENABLING','IRRELEVANT']); SEED=42

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def atomic(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); t=path.with_name(path.name+'.tmp'); t.write_text(data,encoding='utf-8'); os.replace(t,path)
def save_csv(path,df):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); t=path.with_name(path.name+'.tmp'); df.to_csv(t,index=False); os.replace(t,path)
def dump(path,obj): atomic(path,json.dumps(obj,indent=2,ensure_ascii=False,default=str))
def read_csv(path):
    d=pd.read_csv(path,keep_default_na=False,low_memory=False)
    if ID not in d: raise ValueError(f'{path}: missing {ID}')
    ids=pd.to_numeric(d[ID],errors='raise'); assert (ids>0).all() and (ids%1==0).all(), 'Invalid family ID'
    d[ID]=ids.astype('int64'); assert d[ID].is_unique, f'Duplicates in {path}'
    return d

def norm(s): return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',str(s))).strip().casefold()
def fingerprint(d): return [hashlib.sha256((norm(t)+'\x1f'+norm(a)).encode()).hexdigest() for t,a in zip(d[TITLE],d[ABSTRACT])]
def texts(d): return (d[TITLE].astype(str).str.strip()+'\n'+d[ABSTRACT].astype(str).str.strip()).tolist()
def valid_labels(d):
    d=d.copy(); d[LABEL]=d[LABEL].astype(str).str.strip().str.upper()
    if not d[LABEL].isin(CLASSES).all(): raise ValueError('Noncanonical labels')
    return d

def metrics(y,p):
    from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score,fbeta_score,confusion_matrix,classification_report
    y=np.array(y);p=np.array(p); yr=y!='IRRELEVANT';pr=p!='IRRELEVANT'
    return dict(n=len(y),accuracy=float(accuracy_score(y,p)),macro_f1=float(f1_score(y,p,labels=CLASSES,average='macro',zero_division=0)),binary_precision=float(precision_score(yr,pr,zero_division=0)),binary_recall=float(recall_score(yr,pr,zero_division=0)),binary_f2=float(fbeta_score(yr,pr,beta=2,zero_division=0)),binary_f1=float(f1_score(yr,pr,zero_division=0)),confusion=confusion_matrix(y,p,labels=CLASSES).tolist(),per_class=classification_report(y,p,labels=CLASSES,output_dict=True,zero_division=0))

def load_teachers(canonical=None):
    base=read_csv(ROOT/'data/test_original_texts.csv'); fallback=valid_labels(read_csv(ROOT/'data/teacher_verified_4070.csv'))
    ref=valid_labels(read_csv(ROOT/'data/human_reference_300.csv'))
    if canonical is None: return fallback,ref,'verified_4070'
    can=read_csv(canonical)
    if LABEL not in can:
        cols=[x for x in ('label','policy_label','classification') if x in can]
        if len(cols)!=1: raise ValueError('Canonical master needs final_policy_label or label')
        can=can.rename(columns={cols[0]:LABEL})
    can=valid_labels(can)
    if set(can[ID])!=set(base[ID]) or len(can)!=5317: raise ValueError('Canonical master must contain exactly the original 5317 IDs')
    check=can.merge(fallback[[ID,LABEL]],on=ID,suffixes=('','_verified'))
    if (check[LABEL]!=check[LABEL+'_verified']).any(): raise ValueError('Canonical conflicts with preserved verified labels; audit before training')
    for col in (TITLE,ABSTRACT):
        if col in can:
            check=can[[ID,col]].merge(base[[ID,col]],on=ID,suffixes=('','_original'))
            if not (check[col].map(norm)==check[col+'_original'].map(norm)).all(): raise ValueError(f'Canonical {col} differs from original input')
    # use original TEST text; teacher provenance remains explicit even when master has no source column
    provenance=next((x for x in ('teacher_source','engine_provider','classification_source','source_engine','model_source','source') if x in can),None)
    mini=can[[ID,LABEL]+([provenance] if provenance else [])].copy()
    if provenance and provenance!='teacher_source':mini=mini.rename(columns={provenance:'teacher_source'})
    if 'teacher_source' not in mini:mini['teacher_source']='canonical_AI_source_unspecified'
    d=base.merge(mini,on=ID,validate='1:1'); return d,ref,'canonical_5317'
