import json,numpy as np,pandas as pd,sys
from itertools import product
sys.path.insert(0,'/home/claude/team12_innovation_management/evaluation')
ID='docdb_family_id'; rng=np.random.default_rng(0)
cfg=json.load(open('/mnt/user-data/outputs/luca/luca_config.json'))
import importlib.util; sp=importlib.util.spec_from_file_location('K','/home/claude/kag/dani_constants.py'); K=importlib.util.module_from_spec(sp); sp.loader.exec_module(K)
S=pd.read_csv(sys.argv[1])
cls=pd.read_csv('/home/claude/final/PROD_ALL_CLASSIFICATIONS_PROVISIONAL.csv',low_memory=False,usecols=[ID,'p_relevant','final_label','include_in_primary','appln_title','appln_abstract'])
S=S.merge(cls,on=ID)
ann=pd.read_csv('/mnt/user-data/uploads/a79937b2-PROD_HUMAN_REVIEW_BLIND_ANNOTATED.csv')[[ID,'human_label']]
key=pd.read_csv('/home/claude/final/PROD_HUMAN_REVIEW_PRIVATE_KEY.csv')[[ID,'sample_stratum']]
L=pd.concat([pd.read_csv(f'labels_{i}.csv') for i in range(5)])[[ID,'label']].rename(columns={'label':'claude_label'})
S=S.merge(ann,on=ID,how='left').merge(key,on=ID,how='left').merge(L,on=ID,how='left')
def pref(c,P):
    codes=[x.replace(' ','') for x in str(c).split('|')] if isinstance(c,str) else []; return any(x.startswith(p) for x in codes for p in P)
t=(S.appln_title.fillna('')+'. '+S.appln_abstract.fillna('')); direct=S.cpc_codes.apply(lambda c:pref(c,cfg['CPC_DIRECT']))
S['l_pool']=(direct|(S.cpc_codes.apply(lambda c:pref(c,cfg['CPC_BROAD_STORAGE']))&S.cpc_codes.apply(lambda c:pref(c,cfg['CPC_GRID_CONTEXT'])))|t.str.lower().apply(lambda z:any(k in z for k in cfg['SECTOR_KEYWORDS'])))&~(S.cpc_codes.apply(lambda c:pref(c,cfg['CPC_EXCLUDE_PREFIXES']))&~direct)&~t.str.contains(cfg['DOMAIN_EXCLUSION'],case=False,regex=True)
def luca(d,s,m): return d.l_pool&(((d.sim_physical_plant>=s)&(d.sim_physical_plant-d.sim_out_of_scope>=m))|((d.sim_grid_software>=s)&(d.sim_grid_software-d.sim_out_of_scope>=m)))
def dani(d,s,m):
    pm=d.dani_phys-d.dani_neg; sm=d.dani_soft-d.dani_neg
    t1=(d.dani_stage=='tier1')&(((d.dani_phys>=K.CORE_MIN_SIM)&(pm>=K.CORE_MIN_MARGIN))|((d.dani_soft>=K.CORE_MIN_SIM)&(sm>=K.CORE_MIN_MARGIN)))
    t2=(d.dani_stage=='tier2')&(((d.dani_phys>=s)&(pm>=m))|((d.dani_soft>=s)&(sm>=m))); return t1|t2
def ours(d,th): return d.p_relevant>=th
def met(y,p):
    y=np.asarray(y,bool);p=np.asarray(p,bool);tp=(y&p).sum();fp=(~y&p).sum();fn=(y&~p).sum();tn=(~y&~p).sum()
    R=tp/(tp+fn) if tp+fn else np.nan; sp=tn/(tn+fp) if tn+fp else np.nan
    return dict(precision=tp/(tp+fp) if tp+fp else 0,recall=R,f1=2*tp/(2*tp+fp+fn) if tp else 0,accuracy=(tp+tn)/len(y),balanced_acc=(R+sp)/2,TP=int(tp),FP=int(fp),FN=int(fn),TN=int(tn))
B=S[S.set=='blind250'].copy(); B['y']=B.human_label.isin(['CORE','ENABLING'])
N=S[S.set=='new250'].copy(); N['y']=N.claude_label.isin(['CORE','ENABLING'])
# pre-registered recalibration on blind250 (user labels)
g=[(th,met(B.y,ours(B,th))['f1']) for th in np.round(np.arange(0.05,0.5001,0.005),3)]; best_t=max(g,key=lambda z:(z[1],-z[0]))[0]
LG=pd.DataFrame([dict(s=s,m=m,**met(B.y,luca(B,s,m))) for s,m in product([0.55,0.6,0.65,0.7,0.75,0.8,0.85],[0,0.015,0.03,0.045,0.06,0.075,0.1])]).sort_values(['f1','balanced_acc','precision','s','m'],ascending=[False,False,False,True,True]).iloc[0]
DG=pd.DataFrame([dict(s=s,m=m,**met(B.y,dani(B,s,m))) for s,m in product(K.SIMILARITY_GRID,K.MARGIN_GRID)]).sort_values(['f1','precision'],ascending=False).iloc[0]
cfgs={'ours_original(0.211)':lambda d:ours(d,0.2109),f'ours_recal({best_t})':lambda d:ours(d,best_t),'dani_original(0.60/0.075)':lambda d:dani(d,0.60,0.075),f'dani_recal({DG.s}/{DG.m})':lambda d:dani(d,DG.s,DG.m),'luca_original(0.55/0)':lambda d:luca(d,0.55,0.0),f'luca_recal({LG.s}/{LG.m})':lambda d:luca(d,LG.s,LG.m)}
out={'recalibration_on_blind250':dict(ours=best_t,dani=[DG.s,DG.m],luca=[LG.s,LG.m]),'check_dani_vs_original_flag':None}
R=B[B.sample_stratum=='simple_random']
for nm,d in [('new250_claude_labels',N),('blind_random150_user_labels(in-sample for recal)',R)]:
    out[nm]={k:met(d.y,f(d)) for k,f in cfgs.items()}; out[nm]['prevalence']=float(d.y.mean()); out[nm]['n']=len(d)
# bootstrap on new250: ours_recal vs others recal, ours_original vs others original
idx=rng.integers(0,len(N),(5000,len(N))); Y=N.y.values[idx]
def F(P): tp=(Y&P).sum(1);fp=(~Y&P).sum(1);fn=(Y&~P).sum(1); return 2*tp/np.maximum(2*tp+fp+fn,1)
pr={k:f(N).values.astype(bool)[idx] for k,f in cfgs.items()}; ks=list(cfgs)
for a,b in [(ks[0],ks[2]),(ks[0],ks[4]),(ks[1],ks[3]),(ks[1],ks[5])]:
    dd=F(pr[a])-F(pr[b]); out['new250_claude_labels'][f'dF1 {a} - {b}']=[float(dd.mean()),*np.percentile(dd,[2.5,97.5]).tolist()]
json.dump(out,open('eval2_metrics.json','w'),indent=1,default=float)
for k,v in out.items():
    print('##',k)
    if isinstance(v,dict):
        for kk,vv in v.items(): print('  ',kk, {a:round(b,3) for a,b in vv.items() if a in('precision','recall','f1')} if isinstance(vv,dict) and 'f1' in vv else vv)
S.drop(columns=['appln_title','appln_abstract']).to_csv('eval2_all.csv',index=False)
