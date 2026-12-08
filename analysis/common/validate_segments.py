"""Blind validation of the technology segments (common/segments.py).
Two samples judged by an independent reviewer who did not write the rules: (a) 12 families per segment drawn from
the rule hits, judged YES / PARTLY / NO; (b) 150 random families of 2016-2023 tagged from scratch with every
applicable segment (recall and unbiased precision). The samples contain PATSTAT titles and abstracts and stay in
data_private/validation; only the summary table is published."""
import pandas as pd, sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).parent)]
import segments as SG
V = Path(__file__).parent.parent / 'data_private' / 'validation'
code={'BESS':'Battery energy storage (any chemistry)','LIION':'Lithium-ion batteries','NONLI':'Sodium & other non-lithium batteries','FLOW':'Flow batteries','SUPERCAP':'Supercapacitors','PHS':'Pumped hydro','AIR':'Compressed / liquid air','THERMAL':'Thermal & Carnot batteries','H2':'Hydrogen / power-to-X','MECH':'Mechanical: flywheel & gravity','BMS':'Battery management & state estimation','EMS':'Grid control & energy management','PCS':'Power conversion (PCS, inverters)','SAFETY':'Safety & thermal management','EV':'EV charging & V2G'}
old_name={'Safety, thermal management & enclosures':'Safety & thermal management'}
s0=pd.read_csv(str(V.parent)+'/step0_primary_min.csv.gz')
s0['text']=(s0.appln_title.fillna('')+'. '+s0.appln_abstract.fillna('')).str.lower()
# recall sample
r=pd.read_csv(V/'seg_recall_judged.csv'); rk=pd.read_csv(V/'seg_recall_key.csv'); t=rk.merge(r,on='item_id'); t['segments']=t.segments.fillna('')
x=s0[s0.docdb_family_id.isin(t.docdb_family_id)]
seg=SG.segments(x[['docdb_family_id','cpc_codes','text']])
T=set((f,code[c]) for f,s in zip(t.docdb_family_id,t.segments) for c in s.split('|') if c in code)
P=set(zip(seg.docdb_family_id,seg.segment))
rows=[]
for s in code.values():
    t_=set(f for f,g in T if g==s); p_=set(f for f,g in P if g==s)
    rows.append(dict(segment=s,random_sample_judge=len(t_),random_sample_rules=len(p_),recall=len(t_&p_)/len(t_) if t_ else float('nan'),precision_random=len(t_&p_)/len(p_) if p_ else float('nan')))
R=pd.DataFrame(rows).set_index('segment')
# precision sample: 12 items per segment drawn from OLD rule hits
j=pd.read_csv(V/'seg_precision_judged.csv'); k=pd.read_csv(V/'seg_precision_key.csv'); a=k.merge(j,on='item_id'); a['segment']=a.segment.replace(old_name)
y=s0[s0.docdb_family_id.isin(a.docdb_family_id)]
seg2=SG.segments(y[['docdb_family_id','cpc_codes','text']]); P2=set(zip(seg2.docdb_family_id,seg2.segment))
a['still']=[(f,s) in P2 for f,s in zip(a.docdb_family_id,a.segment)]
def prec(d): return pd.Series({'strict':(d.verdict=='YES').mean(),'lenient':(d.verdict!='NO').mean(),'n':len(d)})
old=a.groupby('segment').apply(prec); new=a[a.still].groupby('segment').apply(prec)
Pq=pd.concat({'old rules':old,'revised rules':new},axis=1)
out=pd.concat([Pq.droplevel(0,axis=1).set_axis(['old_strict','old_lenient','old_n','new_strict','new_lenient','new_n'],axis=1),R],axis=1)

out.index.name = "segment"
out.round(3).to_csv(V.parent / "seg_validation_summary.csv")
# entity audit
k = pd.read_csv(V / "audit_pairs_key.csv").merge(pd.read_csv(V / "audit_pairs_judged.csv"), on="pair_id")
pd.crosstab(k.layer, k.verdict, margins=True).to_csv(V.parent / "entity_audit_summary_before_fix.csv")
print(out.round(2).to_string())
