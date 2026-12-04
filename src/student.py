import os
"""Train/evaluate small supervised classifiers, then predict all PROD candidates.
No generative model is invoked here. Labels from teachers are weak supervision.
"""
from common import *
import joblib
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss
from sklearn.preprocessing import normalize
from sklearn.utils import resample
import importlib.metadata as md

ENCODER='AI-Growth-Lab/PatentSBERTa'

def version_info():
    out={}
    for x in ['numpy','pandas','scikit-learn','torch','transformers','sentence-transformers','huggingface-hub','joblib']:
        try:out[x]=md.version(x)
        except md.PackageNotFoundError:pass
    return out

def resolve_model(name,revision=None):
    from huggingface_hub import HfApi
    return revision or HfApi().model_info(name).sha

def encoder(revision,device=None):
    from sentence_transformers import SentenceTransformer
    m=SentenceTransformer(ENCODER,revision=revision,device=device,trust_remote_code=False)
    m.max_seq_length=512
    return m

def embeddings(model,d,batch=32):
    # Chunk by token count, not character count; preserves the end of long abstracts.
    # Title/abstract supplied as one document, chunks pooled equally, then normalized.
    tok=model.tokenizer; size=model.max_seq_length-8
    chunks=[]; owner=[]; count=np.zeros(len(d),dtype=np.int32)
    for i,t in enumerate(texts(d)):
        ids=tok.encode(t,add_special_tokens=False,verbose=False)
        if len(ids)<=size: parts=[t]
        else: parts=[tok.decode(ids[s:s+size],skip_special_tokens=True) for s in range(0,len(ids),size-32)]
        chunks.extend(parts);owner.extend([i]*len(parts));count[i]=len(parts)
    e=model.encode(chunks,batch_size=batch,normalize_embeddings=True,show_progress_bar=False,convert_to_numpy=True).astype('float32')
    out=np.zeros((len(d),e.shape[1]),dtype='float32');np.add.at(out,owner,e);out/=count[:,None]
    return normalize(out).astype('float32')

def cache_embeddings(model,d,cache,batch=32,chunk=512):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True); parts=[]
    for s in range(0,len(d),chunk):
        p=cache/f'{s:08}.npy'; sub=d.iloc[s:s+chunk]
        if p.exists(): a=np.load(p,allow_pickle=False)
        else:
            a=embeddings(model,sub,batch);tmp=p.with_suffix('.tmp.npy');np.save(tmp,a);os.replace(tmp,p)
        assert len(a)==len(sub) and np.isfinite(a).all();parts.append(a)
        if s% (chunk*10)==0 or s+chunk>=len(d):print('Embeddings',min(s+chunk,len(d)),'/',len(d),flush=True)
    return np.concatenate(parts)

def prob(model,X):
    p=model.predict_proba(X);return p[:,[list(model.classes_).index(c) for c in CLASSES]]
def prob_batches(model,X,chunk=1024):
    return np.concatenate([prob(model,X[i:i+chunk]) for i in range(0,len(X),chunk)])
def temp(p,t):
    a=np.log(np.clip(p,1e-8,1))/t;a-=a.max(1,keepdims=True);a=np.exp(a);return a/a.sum(1,keepdims=True)
def fit_temp(p,y):
    return float(minimize_scalar(lambda t:log_loss(y,temp(p,t),labels=CLASSES),bounds=(0.25,5),method='bounded').x)
def nearest(x,bank,block=512):
    return np.concatenate([(x[i:i+block]@bank.T).max(1) for i in range(0,len(x),block)])
def predictions(p,rel_threshold=.5):
    # Binary relevance decision separated from CORE/ENABLING distinction.
    return np.where(p[:,:2].sum(1)>=rel_threshold,CLASSES[np.argmax(p[:,:2],axis=1)],'IRRELEVANT')
def split_teacher(d,ref):
    d=d.copy();d['text_hash']=fingerprint(d); refhash=set(fingerprint(ref));refids=set(ref[ID])
    d=d[~d[ID].isin(refids)&~d.text_hash.isin(refhash)].reset_index(drop=True)
    if len(d)<100:raise ValueError('Too few eligible teacher rows')
    sf=os.environ.get('TEAM12_SPLIT_FILE')
    if sf and os.path.exists(sf):  # authoritative split (the fold assignment depends on the scikit-learn version)
        s=pd.read_csv(sf); pos=pd.Series(np.arange(len(d)),index=d[ID])
        tr=pos.loc[s[s.split=='dev'][ID]].to_numpy(); cal=pos.loc[s[s.split=='calibration'][ID]].to_numpy()
        return d,tr,np.array([],dtype=int),cal
    # Group exact normalized duplicates, so no duplicate text crosses splits.
    split=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    folds=[te for _,te in split.split(d,d[LABEL],d.text_hash)]
    tr=np.concatenate(folds[:3]);sel=folds[3];cal=folds[4]
    for idx in (tr,sel,cal):assert set(d.iloc[idx][LABEL])==set(CLASSES)
    return d,tr,sel,cal

def train(out,canonical=None,revision=None,batch=32,device=None,recall_target=.95):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);teacher,ref,origin=load_teachers(canonical)
    d,tr,sel,cal=split_teacher(teacher,ref); y=d[LABEL].to_numpy();revision=resolve_model(ENCODER,revision)
    sig=hashlib.sha256(json.dumps([origin,revision,list(zip(d[ID].tolist(),d.text_hash.tolist(),y.tolist())),sha(__file__)],sort_keys=True).encode()).hexdigest()
    model=encoder(revision,device);X=cache_embeddings(model,d,out/'embedding_cache'/sig,batch)
    xtext=np.array(texts(d),dtype=object)
    tfidf=make_pipeline(FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=60000,sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=60000,sublinear_tf=True))]),LogisticRegression(max_iter=1500,class_weight='balanced',random_state=SEED))
    lr=LogisticRegression(max_iter=1500,class_weight='balanced',random_state=SEED)
    mlp=MLPClassifier(hidden_layer_sizes=(128,64),alpha=.002,max_iter=150,early_stopping=False,n_iter_no_change=10,random_state=SEED)
    models={'tfidf':tfidf,'embedding_lr':lr,'embedding_mlp':mlp}; inputs={'tfidf':xtext,'embedding_lr':X,'embedding_mlp':X}
    # Select on teacher-only holdout; ref300 is never used for selection/calibration.
    reports={}
    for k,m in models.items():
        m.fit(inputs[k][tr],y[tr]);p=prob(m,inputs[k][sel]);reports[k]=metrics(y[sel],predictions(p));print(k,reports[k]['macro_f1'],reports[k]['binary_recall'],flush=True)
    best=max(models,key=lambda k:(reports[k]['binary_f2'],reports[k]['macro_f1']))
    # Keep both independently trained approaches for disagreement detection. Refit train+selection, calibrate only on cal.
    fit=np.concatenate([tr,sel]);temps={}
    for k,m in models.items():
        m.fit(inputs[k][fit],y[fit]);temps[k]=fit_temp(prob(m,inputs[k][cal]),y[cal])
    pcal=temp(prob(models[best],inputs[best][cal]),temps[best]); relevant=y[cal]!='IRRELEVANT'; scores=pcal[:,:2].sum(1)
    candidates=np.unique(np.r_[0.,scores,1.]); admissible=[]
    for t in candidates:
        pred=scores>=t;r=(pred&relevant).sum()/relevant.sum();precision=(pred&relevant).sum()/max(1,pred.sum())
        if r>=recall_target:admissible.append((precision,t,r))
    _,threshold,achieved=max(admissible,key=lambda v:(v[0],v[1]));threshold=float(threshold)
    bank=X[fit].copy(); sim=nearest(X[cal],bank); ood=float(np.quantile(sim,.05));
    selected=predictions(pcal,threshold);cal_metrics=metrics(y[cal],selected)
    refX=embeddings(model,ref,batch); ref_input=np.array(texts(ref),dtype=object) if best=='tfidf' else refX
    refp=temp(prob(models[best],ref_input),temps[best]);refpred=predictions(refp,threshold)
    refmetrics=metrics(ref[LABEL],refpred)
    splits=pd.concat([d.iloc[ix][[ID,LABEL,'text_hash']].assign(split=name) for name,ix in [('train',tr),('selection',sel),('calibration',cal)]]);save_csv(out/'teacher_splits.csv',splits)
    save_csv(out/'reference300_diagnostic.csv',ref[[ID,LABEL]].assign(prediction=refpred,p_core=refp[:,0],p_enabling=refp[:,1],p_irrelevant=refp[:,2]))
    # Preserve text from every available teacher including the diagnostic overlap, but never train on benchmark cases.
    save_csv(out/'teacher_snapshot.csv',teacher)
    obj=dict(models=models,best=best,temperature=temps,threshold=threshold,bank=bank,ood_threshold=ood,encoder_revision=revision,signature=sig)
    tmp=out/'student.tmp.joblib';joblib.dump(obj,tmp,compress=3);os.replace(tmp,out/'student.joblib')
    report=dict(teacher_origin=origin,teacher_count=len(teacher),eligible=len(d),train=len(tr),selection=len(sel),calibration=len(cal),selection_metrics=reports,chosen=best,threshold=threshold,calibration_recall_target=recall_target,calibration_achieved_recall=achieved,calibration_metrics=cal_metrics,reference300_diagnostic=refmetrics,reference_warning='Human-reviewed historical labels; rulebook overlap; NOT independent PROD validation. Neither reference labels nor IDs/text duplicates were used for training/calibration.',ood_threshold=ood,encoder=ENCODER,encoder_revision=revision,versions=version_info(),student_sha256=sha(out/'student.joblib'),teacher_sha256=sha(out/'teacher_snapshot.csv'))
    dump(out/'training_report.json',report);print(json.dumps({k:report[k] for k in ['teacher_count','eligible','chosen','threshold','calibration_achieved_recall','reference300_diagnostic']},indent=2));return report

def cpc_norm(s):return '|'.join(sorted(set(re.sub(r'\s+','',x).upper() for x in str(s).split('|') if x.strip())))
def infer(prod,modeldir,out,batch=32,device=None,confidence=.80,audit_fraction=.02):
    prod=Path(prod);modeldir=Path(modeldir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((prod.parent/'prod_texts_manifest.json').read_text()); assert manifest['environment']=='PROD' and manifest['text_sha256']==sha(prod)
    if not manifest['complete']:print('WARNING: partial retrieval / smoke run; outputs not sector-wide')
    if (out/'qwen_checkpoint.sqlite').exists():raise RuntimeError('Existing Qwen checkpoint: resume review.py or choose a new inference folder; do not overwrite predictions.')
    rep=json.loads((modeldir/'training_report.json').read_text());assert sha(modeldir/'student.joblib')==rep['student_sha256'] and sha(modeldir/'teacher_snapshot.csv')==rep['teacher_sha256']
    if rep['versions'].get('scikit-learn')!=version_info().get('scikit-learn'):raise RuntimeError('Install the training scikit-learn version before loading the model: '+str(rep['versions'].get('scikit-learn')))
    o=joblib.load(modeldir/'student.joblib');d=read_csv(prod);teacher=valid_labels(read_csv(modeldir/'teacher_snapshot.csv'))
    model=encoder(o['encoder_revision'],device);sig=hashlib.sha256((sha(prod)+rep['student_sha256']+sha(__file__)).encode()).hexdigest();X=cache_embeddings(model,d,out/'embedding_cache'/sig,batch);xt=np.array(texts(d),dtype=object)
    pp={k:temp(prob_batches(m,xt if k=='tfidf' else X),o['temperature'][k]) for k,m in o['models'].items()};p=pp[o['best']]; pred=predictions(p,o['threshold']);sim=nearest(X,o['bank'])
    votes=np.array([predictions(v,o['threshold']) for v in pp.values()]); disagree=(votes!=pred).any(0)
    # Conditional confidence of actual selected class; threshold may override argmax.
    chosen_prob=p[np.arange(len(d)),[list(CLASSES).index(c) for c in pred]]
    rel=p[:,:2].sum(1);near=(abs(rel-o['threshold'])<.08);low=chosen_prob<confidence;ood=sim<o['ood_threshold'];missing=d[ABSTRACT].str.strip().eq('').to_numpy();nonenglish=~d['abstract_language'].astype(str).str.lower().eq('en').to_numpy()
    # Deterministic random audit of high-confidence exclusions, independent of novelty routing.
    rng=np.random.default_rng(SEED);audit=(pred=='IRRELEVANT')&(rng.random(len(d))<audit_fraction)
    # Rare CPC prefixes relative to teacher; a signal for review, not exclusion.
    def prefixes(s):return {re.sub(r'\s+','',x)[:4].upper() for x in str(s).split('|') if x.strip()}
    from collections import Counter
    counts=Counter(x for s in teacher.cpc_codes for x in prefixes(s));rare=np.array([any(counts[x]<5 for x in prefixes(s)) for s in d.cpc_codes]);
    # Preserve labels only if current evidence text and CPC match (no silent reuse on changed evidence).
    lookup={i:(h,cpc_norm(c),l,s) for i,h,c,l,s in zip(teacher[ID],fingerprint(teacher),teacher.cpc_codes,teacher[LABEL],teacher.teacher_source)}; dh=fingerprint(d);old=np.array([i in lookup for i in d[ID]]);reusable=np.array([i in lookup and lookup[i][:2]==(h,cpc_norm(c)) for i,h,c in zip(d[ID],dh,d.cpc_codes)])
    flags={'low_confidence':low,'near_relevance_threshold':near,'model_disagreement':disagree,'ood':ood,'rare_cpc':rare,'missing_abstract':missing,'non_english':nonenglish,'random_exclusion_audit':audit,'changed_old_evidence':old&~reusable}
    missing_both=missing&d[TITLE].astype(str).str.strip().eq('').to_numpy();reusable=reusable&~missing_both
    route=np.logical_or.reduce(list(flags.values()))&~reusable&~missing_both
    d=d.assign(student_label=pred,p_core=p[:,0],p_enabling=p[:,1],p_irrelevant=p[:,2],selected_probability=chosen_prob,nearest_training_cosine=sim,review_required=route,reused_teacher=reusable,review_reason=['|'.join(k for k,a in flags.items() if a[i]) if route[i] else '' for i in range(len(d))])
    d['final_policy_label']=np.where(route,'',pred);d['decision_source']=np.where(route,'PENDING_QWEN','student_'+o['best']);d['decision_status']=np.where(route,'pending_review','automatic_provisional')
    d.loc[missing_both,[LABEL,'decision_source','decision_status','review_reason']]=['','PENDING_EVIDENCE','pending_evidence','no_title_or_abstract']
    for i in np.flatnonzero(reusable):
        v=lookup[d.iloc[i][ID]];d.loc[d.index[i],[LABEL,'decision_source','decision_status']]=[v[2],v[3],'reused_teacher_evidence_matched']
    # Stable priority: novel / rare and missing/changing evidence first, then uncertainty/disagreement, then audit.
    d['review_priority']=3*ood+2*rare+2*(old&~reusable)+missing+nonenglish+disagree+near+low+audit
    save_csv(out/'student_predictions.csv',d);queue=d[d.review_required].sort_values(['review_priority','selected_probability',ID],ascending=[False,True,True]);save_csv(out/'qwen_queue.csv',queue)
    summary=dict(n=len(d),prod_sha256=sha(prod),prod_manifest_sha256=sha(prod.parent/'prod_texts_manifest.json'),source_complete=manifest['complete'],reused=int(reusable.sum()),student_auto=int((~route&~reusable&~missing_both).sum()),pending_evidence=int(missing_both.sum()),qwen_pending=len(queue),routing_counts={k:int((v&~reusable).sum()) for k,v in flags.items()},student_sha256=rep['student_sha256'],predictions_sha256=sha(out/'student_predictions.csv'),queue_sha256=sha(out/'qwen_queue.csv'),confidence=confidence,audit_fraction=audit_fraction,warning='Provisional predictions; calibration on teacher labels is not real-world recall; do not treat pending as irrelevant.')
    dump(out/'inference_report.json',summary);print(json.dumps(summary,indent=2));return summary
