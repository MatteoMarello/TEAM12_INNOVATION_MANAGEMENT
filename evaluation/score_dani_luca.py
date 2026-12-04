# Dani (PatentSBERTa anchors + tiered stages) and Luca (sbert-adapt-ub anchors) scores for eval texts
import sys,json,numpy as np,pandas as pd,torch
from sentence_transformers import SentenceTransformer
import dani_baseline as DB
torch.set_num_threads(8)
x=pd.read_csv(sys.argv[1])
t,stage=DB.stages(x); x['dani_stage']=stage.values
m=SentenceTransformer(DB.K.MODEL_ID,device='cpu'); s=DB.anchor_scores(m,t)
for k,v in s.items(): x['dani_'+k]=np.asarray(v)
cfg=json.load(open('luca_config.json'))
m2=SentenceTransformer(cfg['MODEL_ID'],device='cpu'); m2.max_seq_length=cfg['MAX_SEQ_LENGTH']
ti=x.appln_title.fillna('').str.strip(); ab=x.appln_abstract.fillna('').str.strip()
txt=np.where((ti!='')&(ab!=''),ti+'. '+ab,np.where(ab!='',ab,ti)); txt=pd.Series(txt).str.replace(r'\s+',' ',regex=True).str.strip().tolist()
E=m2.encode(txt,batch_size=32,normalize_embeddings=True,convert_to_tensor=True)
for k,n in [('ANCHORS_PHYSICAL_PLANT','sim_physical_plant'),('ANCHORS_GRID_SOFTWARE','sim_grid_software'),('ANCHORS_OUT_OF_SCOPE','sim_out_of_scope')]:
    A=m2.encode(cfg[k],normalize_embeddings=True,convert_to_tensor=True); x[n]=(E@A.T).max(dim=1).values.numpy()
x.drop(columns=['appln_title','appln_abstract']).to_csv(sys.argv[2],index=False); print('done',len(x))
