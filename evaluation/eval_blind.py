import json,re,numpy as np,pandas as pd
from itertools import product
rng=np.random.default_rng(42)
"""Blind PROD evaluation: our pipeline vs the teammates' Step-0 methods on the same 250 families.
Private inputs (contain PATSTAT texts, not in the public repo) are read from $TEAM12_PRIVATE:
  PROD_HUMAN_REVIEW_BLIND_ANNOTATED.csv, PROD_HUMAN_REVIEW_PRIVATE_KEY.csv, eval_texts.csv (blind250 + ref300 texts),
  luca_scores.csv (output of evaluation/luca_score.py), PROD_ALL_CLASSIFICATIONS_PROVISIONAL.csv (not needed here)"""
import os
H=os.path.dirname(os.path.abspath(__file__)); PV=os.environ.get('TEAM12_PRIVATE','private')
cfg=json.load(open(os.path.join(H,'luca_config.json')))
ann=pd.read_csv(os.path.join(PV,'PROD_HUMAN_REVIEW_BLIND_ANNOTATED.csv'))
key=pd.read_csv(os.path.join(PV,'PROD_HUMAN_REVIEW_PRIVATE_KEY.csv'))
sc=pd.read_csv(os.path.join(PV,'luca_scores.csv'))
tx=pd.read_csv(os.path.join(PV,'eval_texts.csv'))
def pref(cpc,P):
    codes=[c.replace(' ','') for c in str(cpc or '').replace(',', '|').replace(';','|').split('|')] if isinstance(cpc,str) else []
    return any(c.startswith(p) for c in codes for p in P)
def luca_frame(s):
    d=tx[tx.set==s].merge(sc[sc.set==s],on=['set','docdb_family_id'])
    t=d.appln_title.fillna('')+'. '+d.appln_abstract.fillna('')
    kw=t.str.lower().apply(lambda z:any(k in z for k in cfg['SECTOR_KEYWORDS']))
    direct=d.cpc_codes.apply(lambda c:pref(c,cfg['CPC_DIRECT']))
    broad=d.cpc_codes.apply(lambda c:pref(c,cfg['CPC_BROAD_STORAGE'])); grid=d.cpc_codes.apply(lambda c:pref(c,cfg['CPC_GRID_CONTEXT']))
    d['luca_retrieved']=direct|(broad&grid)|kw
    d['luca_cpc_excl']=d.cpc_codes.apply(lambda c:pref(c,cfg['CPC_EXCLUDE_PREFIXES']))&~direct
    d['luca_domain_excl']=t.str.contains(cfg['DOMAIN_EXCLUSION'],case=False,regex=True)
    d['luca_pool']=d.luca_retrieved&~d.luca_cpc_excl&~d.luca_domain_excl
    d['pm']=d.sim_physical_plant-d.sim_out_of_scope; d['sm']=d.sim_grid_software-d.sim_out_of_scope
    d['y']=d.human_label.isin(['CORE','ENABLING']).astype(int); return d
def lpred(d,s,m): return d.luca_pool&(((d.sim_physical_plant>=s)&(d.pm>=m))|((d.sim_grid_software>=s)&(d.sm>=m)))
def met(y,p):
    y=np.asarray(y).astype(int);p=np.asarray(p).astype(int);tp=((y==1)&(p==1)).sum();fp=((y==0)&(p==1)).sum();fn=((y==1)&(p==0)).sum();tn=((y==0)&(p==0)).sum()
    P=tp/(tp+fp) if tp+fp else 0;R=tp/(tp+fn) if tp+fn else np.nan;sp=tn/(tn+fp) if tn+fp else np.nan
    return dict(n=len(y),TP=int(tp),FP=int(fp),FN=int(fn),TN=int(tn),accuracy=(tp+tn)/len(y),precision=P,recall=R,f1=2*tp/(2*tp+fp+fn) if tp else 0,balanced_acc=(R+sp)/2,selected=int(p.sum()))
SG=[0.55,0.60,0.65,0.70,0.75,0.80,0.85]; MG=[0.0,0.015,0.03,0.045,0.06,0.075,0.1]
# Luca thresholds: their own selection rule (max F1, then BA, precision) calibrated on the team's human ref300 (independent of the blind sample)
r3=luca_frame('ref300')
rows=[dict(s=s,m=m,**met(r3.y,lpred(r3,s,m))) for s,m in product(SG,MG)]
g=pd.DataFrame(rows).sort_values(['f1','balanced_acc','precision','s','m'],ascending=[False,False,False,True,True]); best=g.iloc[0]
bl=luca_frame('blind250').merge(key,on='docdb_family_id').merge(ann[['docdb_family_id','human_note']],on='docdb_family_id')
bl['ours']=bl.final_label.isin(['CORE','ENABLING']); bl['ours_primary']=bl.include_in_primary&bl.ours
bl['dani']=bl.dani_selected.astype(bool); bl['luca']=lpred(bl,best.s,best.m)
# oracle (best possible thresholds chosen ON the random sample itself: optimistic upper bound for the anchor method)
rnd=bl[bl.sample_stratum=='simple_random']
og=pd.DataFrame([dict(s=s,m=m,**met(rnd.y,lpred(rnd,s,m))) for s,m in product(SG,MG)]).sort_values('f1',ascending=False).iloc[0]
bl['luca_oracle']=lpred(bl,og.s,og.m)
M={'ours':'Nostro metodo (etichetta finale)','ours_primary':'Nostro metodo (set primario)','dani':'Metodo Dani (regola ancore)','luca':'Metodo Luca (ancore, soglie su ref300)','luca_oracle':'Metodo Luca (soglie ottimali a posteriori)'}
out={'luca_thresholds_ref300':dict(s=float(best.s),m=float(best.m),ref300_f1=float(best.f1)),'luca_oracle_thresholds':dict(s=float(og.s),m=float(og.m))}
for name,sub in [('random150',rnd.index),('targeted100',bl[bl.sample_stratum!='simple_random'].index),('all250',bl.index)]:
    d=bl.loc[sub]; out[name]={k:met(d.y,d[k]) for k in M}
# 3-class for ours
for name,d in [('random150',bl.loc[rnd.index]),('all250',bl)]:
    from sklearn.metrics import f1_score,accuracy_score,confusion_matrix
    yl=d.human_label; pl=d.final_label.fillna('IRRELEVANT')
    out[name]['ours_3class']=dict(accuracy=accuracy_score(yl,pl),macro_f1=f1_score(yl,pl,average='macro'),labels=['CORE','ENABLING','IRRELEVANT'],confusion=confusion_matrix(yl,pl,labels=['CORE','ENABLING','IRRELEVANT']).tolist())
# paired bootstrap on random150
d=bl.loc[rnd.index].reset_index(drop=True); B=5000; idx=rng.integers(0,len(d),(B,len(d)))
def f1(y,p): tp=(y&p).sum(1);fp=(~y&p).sum(1);fn=(y&~p).sum(1); return 2*tp/np.maximum(2*tp+fp+fn,1)
def rec(y,p): return (y&p).sum(1)/np.maximum(y.sum(1),1)
Y=d.y.values.astype(bool)[idx]
for o in ['dani','luca','luca_oracle']:
    O=d.ours.values[idx];T=d[o].values.astype(bool)[idx]
    out['random150'][f'diff_ours_vs_{o}']={'f1':[float(np.mean(f1(Y,O)-f1(Y,T))),*np.percentile(f1(Y,O)-f1(Y,T),[2.5,97.5]).tolist()],'recall':[float(np.mean(rec(Y,O)-rec(Y,T))),*np.percentile(rec(Y,O)-rec(Y,T),[2.5,97.5]).tolist()]}
# PROD extrapolation from random sample
N=159187; prev=d.y.mean(); pb=Y.mean(1)
out['random150']['prod_extrapolation']=dict(prevalence=prev,ci=np.percentile(pb,[2.5,97.5]).tolist(),est_relevant=N*prev,est_relevant_ci=(N*np.percentile(pb,[2.5,97.5])).tolist())
# failure analysis: human-relevant families lost by each teammate component (all 250)
rel=bl[bl.y==1]
out['loss_analysis_all250_relevant']=dict(n_relevant=len(rel),not_in_luca_retrieval=int((~rel.luca_retrieved).sum()),luca_cpc_exclusion=int((rel.luca_retrieved&rel.luca_cpc_excl).sum()),luca_domain_regex=int((rel.luca_retrieved&~rel.luca_cpc_excl&rel.luca_domain_excl).sum()),luca_threshold=int((rel.luca_pool&~rel.luca).sum()),dani_missed=int((~rel.dani).sum()),ours_missed=int((~rel.ours).sum()))
out['by_qa_stratum_random150']=bl.loc[rnd.index].groupby('qa_stratum').apply(lambda z:pd.Series(dict(n=len(z),human_rel=int(z.y.sum()),ours_tp=int((z.y&z.ours).sum()),dani_tp=int((z.y.astype(bool)&z.dani).sum()),luca_tp=int((z.y.astype(bool)&z.luca).sum())))).to_dict('index')
# examples of relevant patents missed by both teammates but found by us
ex=bl[(bl.y==1)&bl.ours&~bl.dani&~bl.luca][['docdb_family_id','human_label','appln_title','luca_domain_excl','luca_cpc_excl','luca_retrieved','qa_stratum']]
ex.to_csv('missed_by_teammates_found_by_us.csv',index=False)
ex2=bl[(bl.y==1)&~bl.ours][['docdb_family_id','human_label','final_label','p_relevant','appln_title','human_note']]; ex2.to_csv('missed_by_us.csv',index=False)
ex3=bl[(bl.y==0)&bl.ours][['docdb_family_id','final_label','p_relevant','appln_title','human_note']]; ex3.to_csv('false_positives_ours.csv',index=False)
bl.drop(columns=['appln_title','appln_abstract']).to_csv('blind250_all_methods.csv',index=False)
json.dump(out,open('blind_eval_metrics.json','w'),indent=1,default=float)
def show(o):
    for k,v in o.items():
        if isinstance(v,dict) and 'f1' in v and 'TP' in v: print(f"  {k:12s} P {v['precision']:.3f} R {v['recall']:.3f} F1 {v['f1']:.3f} acc {v['accuracy']:.3f} TP{v['TP']} FP{v['FP']} FN{v['FN']} sel {v['selected']}")
        else: print(' ',k,v)
for k in out: print(k); show(out[k]) if isinstance(out[k],dict) else print(out[k])
print(g.head(3)[['s','m','precision','recall','f1','selected']])
print(len(ex),'missed by both teammates found by us; we miss',len(ex2),'; our FP',len(ex3))
