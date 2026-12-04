import sys;sys.path.insert(0,'/content/TEAM12_LOCAL_PIPELINE')
from common import *
import json
ref=read_csv('/content/TEAM12_LOCAL_PIPELINE/ref300_split.csv')
S=json.load(open('/content/teacher_bench/summary.json'))
for f in ['q4b_fs','q8b4_fs']:
    try: r=read_csv(f'/content/teacher_bench/{f}.csv').merge(ref[[ID,LABEL,'ref_split']],on=ID)
    except Exception as e: print(f,'missing');continue
    b=S[f+'.csv']['bias'];z=r[['z_core','z_enabling','z_irrelevant']].to_numpy()+np.array(b);p=np.exp(z-z.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    rel=p[:,:2].sum(1);conf=np.maximum(rel,1-rel);yb=r[LABEL].ne('IRRELEVANT').to_numpy();pb=rel>=0.5;lab=CLASSES[p.argmax(1)]
    for sp in ['ref_dev','ref_test']:
        m=(r.ref_split==sp).to_numpy()
        print(f,sp,' '.join(f'c>={t}: cov {((conf>=t)&m).sum()/m.sum():.2f} binacc {(pb==yb)[(conf>=t)&m].mean():.3f} 3acc {(lab==r[LABEL].to_numpy())[(conf>=t)&m].mean():.3f}' for t in (0.5,0.7,0.8,0.9,0.95)))
