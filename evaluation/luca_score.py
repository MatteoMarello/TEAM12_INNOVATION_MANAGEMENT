# Re-applies the teammates' Step-0 anchor-similarity scorer (step0_luca.ipynb) to given texts. Constants copied verbatim.
import json,sys,numpy as np,pandas as pd,torch
from sentence_transformers import SentenceTransformer
cfg=json.load(open(sys.argv[1])); x=pd.read_csv(sys.argv[2])
torch.set_num_threads(8)
m=SentenceTransformer(cfg['MODEL_ID'],device='cpu'); m.max_seq_length=cfg['MAX_SEQ_LENGTH']
t=x.appln_title.fillna('').str.strip(); a=x.appln_abstract.fillna('').str.strip()
txt=np.where((t!='')&(a!=''),t+'. '+a,np.where(a!='',a,t)); txt=pd.Series(txt).str.replace(r'\s+',' ',regex=True).str.strip().tolist()
E=m.encode(txt,batch_size=32,normalize_embeddings=True,convert_to_tensor=True)
for k,n in [('ANCHORS_PHYSICAL_PLANT','sim_physical_plant'),('ANCHORS_GRID_SOFTWARE','sim_grid_software'),('ANCHORS_OUT_OF_SCOPE','sim_out_of_scope')]:
    A=m.encode(cfg[k],normalize_embeddings=True,convert_to_tensor=True); x[n]=(E@A.T).max(dim=1).values.numpy()
x[['set','docdb_family_id','sim_physical_plant','sim_grid_software','sim_out_of_scope']].to_csv(sys.argv[3],index=False); print('done',len(x))
