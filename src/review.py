"""Local Qwen adjudication, resumable SQLite, and transparent export."""
from common import *
import sqlite3, time, gc, zipfile
from datetime import datetime, timezone

QWEN='Qwen/Qwen3-4B-Instruct-2507'
POLICY=ROOT/'data/qwen_policy.txt'
RULES={f'R{i:02}' for i in range(1,13)}
SEGMENTS={'BESS','FLOW_BATTERY','PUMPED_HYDRO','COMPRESSED_AIR_LIQUID_AIR','GRAVITY_FLYWHEEL_MECHANICAL','THERMAL_TO_ELECTRICITY','POWER_TO_X_TO_POWER','CROSS_CUTTING_STORAGE','OTHER_IN_SCOPE','OUT_OF_SCOPE'}
FIELDS={'gate_s','gate_u','label','primary_rule','technology_segment','evidence_source','evidence_excerpt','reason'}

def validate(raw,row):
    s=raw.strip();s=re.sub(r'^```(?:json)?\s*|\s*```$','',s,flags=re.I);v=json.loads(s)
    if not isinstance(v,dict) or set(v)!=FIELDS:raise ValueError('Unexpected output fields')
    if any(type(v[k]) is not bool for k in ('gate_s','gate_u')):raise ValueError('Gates must be booleans')
    l=v['label'];positive=l in ('CORE','ENABLING')
    if l not in CLASSES or positive!=(v['gate_s'] and v['gate_u']):raise ValueError('Gate/label contradiction')
    if v['primary_rule'] not in RULES or v['technology_segment'] not in SEGMENTS or positive==(v['technology_segment']=='OUT_OF_SCOPE'):raise ValueError('Rule/segment invalid')
    if any(not isinstance(v[k],str) for k in ('evidence_source','evidence_excerpt','reason')) or not v['reason'].strip():raise ValueError('Invalid evidence fields')
    source=v['evidence_source'].lower();quote=v['evidence_excerpt']; sources={'title':str(row[TITLE]),'abstract':str(row[ABSTRACT])}
    if source=='none':
        if quote or any(x.strip() for x in sources.values()):raise ValueError('Missing source')
    elif source not in sources or not quote.strip() or quote not in sources[source]:raise ValueError('Evidence quote not verbatim')
    return v

def load_model(name,revision=None,quantized=False):
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
    from huggingface_hub import HfApi
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Qwen review needs a GPU in this notebook. CPU is not enabled by default to avoid multi-day jobs.')
    revision=revision or HfApi().model_info(name).sha
    tok=AutoTokenizer.from_pretrained(name,revision=revision,trust_remote_code=False);tok.padding_side='left'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    kwargs=dict(revision=revision,trust_remote_code=False,device_map={'':0},torch_dtype=torch.float16)
    if quantized:kwargs['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16)
    m=AutoModelForCausalLM.from_pretrained(name,**kwargs).eval();return m,tok,revision

def request_text(tok,row,retry=False):
    fields={'title':str(row[TITLE]),'abstract':str(row[ABSTRACT]),'cpc_codes':str(row.get('cpc_codes',''))}
    user='Classify this one patent family using only its supplied evidence. Return exactly the JSON fields from the policy. '+('Your earlier output was invalid. Copy a continuous verbatim excerpt, ensure both gates and label agree, and output JSON only. ' if retry else '')+json.dumps(fields,ensure_ascii=False)
    return tok.apply_chat_template([{'role':'system','content':POLICY.read_text()},{'role':'user','content':user}],tokenize=False,add_generation_prompt=True,enable_thinking=False)

def generate(m,tok,rows,retry=False,max_tokens=384):
    import torch
    prompts=[request_text(tok,r,retry) for r in rows];inp=tok(prompts,return_tensors='pt',padding=True,add_special_tokens=False,truncation=False)
    # No silent truncation. T4 default cap keeps KV memory bounded.
    if inp['input_ids'].shape[1]+max_tokens>8192:raise ValueError('Packet exceeds review context budget; cannot truncate evidence automatically')
    inp={k:v.to(m.device) for k,v in inp.items()};width=inp['input_ids'].shape[1]
    with torch.inference_mode(): out=m.generate(**inp,max_new_tokens=max_tokens,do_sample=False,pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:,width:],skip_special_tokens=True)

def run_review(inference_dir,max_cases=500,batch=4,model_name=QWEN,revision=None,quantized=False):
    from huggingface_hub import HfApi
    work=Path(inference_dir);r=json.loads((work/'inference_report.json').read_text());qfile=work/'qwen_queue.csv';assert sha(qfile)==r['queue_sha256']
    q=read_csv(qfile)
    if not len(q):return export(work)
    # Pin revision on first use; restarting uses that exact revision. Different config is a new run.
    lock=work/'qwen_config.json'
    if lock.exists():
        cfg=json.loads(lock.read_text());assert cfg['model']==model_name and cfg['quantized']==quantized and (revision is None or revision==cfg['revision']) and cfg['queue_sha256']==sha(qfile) and cfg['policy_sha256']==sha(POLICY) and cfg['code_sha256']==sha(__file__), 'Review config changed; use a new inference folder'
        revision=cfg['revision']
    else:
        revision=revision or HfApi().model_info(model_name).sha;cfg=dict(model=model_name,revision=revision,quantized=quantized,queue_sha256=sha(qfile),policy_sha256=sha(POLICY),code_sha256=sha(__file__));dump(lock,cfg)
    db=sqlite3.connect(work/'qwen_checkpoint.sqlite');db.execute('CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY, valid INTEGER NOT NULL, payload TEXT, raw TEXT, error TEXT, seconds REAL)');db.commit()
    done={x[0] for x in db.execute('SELECT id FROM reviews WHERE valid=1')};todo=q[~q[ID].isin(done)];todo=todo if max_cases is None else todo.head(int(max_cases));print('Queue:',len(q),'valid previously:',len(done),'this run:',len(todo),flush=True)
    if not len(todo):db.close();return export(work)
    import torch
    gc.collect();torch.cuda.empty_cache()
    m,tok,rev=load_model(model_name,revision,quantized)
    def process(rows):
        started=time.perf_counter()
        try: raws=generate(m,tok,rows)
        except Exception as e:
            if len(rows)>1:
                gc.collect();import torch;torch.cuda.empty_cache();mid=len(rows)//2;process(rows[:mid]);process(rows[mid:]);return
            raws=[''];initial_error=str(e)
        else:initial_error=''
        for row,raw in zip(rows,raws):
            v=None;err=initial_error
            try:v=validate(raw,row)
            except Exception as e:
                err=str(e)
                try:
                    raw=generate(m,tok,[row],retry=True)[0];v=validate(raw,row);err=''
                except Exception as e2:err+='; retry: '+str(e2)
            db.execute('INSERT OR REPLACE INTO reviews VALUES(?,?,?,?,?,?)',(int(row[ID]),int(v is not None),json.dumps(v,ensure_ascii=False) if v else '',raw,err,(time.perf_counter()-started)/len(rows)));db.commit()
    try:
        for i in range(0,len(todo),batch):
            process(todo.iloc[i:i+batch].to_dict('records'))
            if i%(batch*10)==0 or i+batch>=len(todo):print('Processed',min(i+batch,len(todo)),'/',len(todo),'valid total',db.execute('SELECT COUNT(*) FROM reviews WHERE valid=1').fetchone()[0],flush=True)
    finally:db.close();del m,tok;gc.collect();import torch;torch.cuda.empty_cache()
    return export(work)

def export(work):
    work=Path(work);rep=json.loads((work/'inference_report.json').read_text());p=work/'student_predictions.csv';assert sha(p)==rep['predictions_sha256'];d=read_csv(p);q=read_csv(work/'qwen_queue.csv');assert sha(work/'qwen_queue.csv')==rep['queue_sha256'];ids=set(q[ID]);reviewed=[]
    if (work/'qwen_checkpoint.sqlite').exists():
        cfg=json.loads((work/'qwen_config.json').read_text());assert cfg['queue_sha256']==rep['queue_sha256'];db=sqlite3.connect(work/'qwen_checkpoint.sqlite');reviewed=db.execute('SELECT id,valid,payload,raw,error,seconds FROM reviews').fetchall();db.close();assert {r[0] for r in reviewed}<=ids
    d=d.set_index(ID,drop=False);audit=[]
    for i,ok,payload,raw,error,seconds in reviewed:
        audit.append({ID:i,'valid':ok,'payload':payload,'raw':raw,'error':error,'seconds':seconds})
        if ok:
            v=validate(payload,d.loc[i]);d.loc[i,[LABEL,'decision_source','decision_status']]=[v['label'],'local_Qwen','qwen_reviewed_AI'];
            for k,value in v.items():d.loc[i,'qwen_'+k]=str(value) if isinstance(value,bool) else value
    d=d.reset_index(drop=True);pending=d[LABEL].eq('');assert set(d.loc[~pending,LABEL])<=set(CLASSES)
    # No pending ID is silently converted to IRRELEVANT; provisional exports are clearly marked.
    save_csv(work/'PROD_ALL_CLASSIFICATIONS_PROVISIONAL.csv',d);save_csv(work/'PROD_PENDING_REVIEW.csv',d[pending]);save_csv(work/'PROD_RELEVANT_PROVISIONAL.csv',d[d[LABEL].isin(['CORE','ENABLING'])]);save_csv(work/'QWEN_REVIEW_AUDIT.csv',pd.DataFrame(audit,columns=[ID,'valid','payload','raw','error','seconds']))
    # Separate independent PROD human review sample, blinded, with simple random component plus targeted risk cases.
    # Exclude original TEST families and historical benchmark IDs; do not use for tuning if serving as final test.
    prior=set(read_csv(ROOT/'data/test_original_texts.csv')[ID]);ref=set(read_csv(ROOT/'data/human_reference_300.csv')[ID]);pool=d[~d[ID].isin(prior|ref)]; random=pool.sample(n=min(250,len(pool)),random_state=SEED);rest=pool[~pool[ID].isin(random[ID])];risk=rest.sort_values(['review_priority','nearest_training_cosine'],ascending=[False,True]).head(100);sample=pd.concat([random.assign(sample_stratum='simple_random'),risk.assign(sample_stratum='targeted_risk')]);cols=[ID,TITLE,ABSTRACT,'cpc_codes','sample_stratum'];save_csv(work/'PROD_HUMAN_REVIEW_BLIND.csv',sample[cols].assign(human_label=''));save_csv(work/'PROD_HUMAN_REVIEW_PRIVATE_KEY.csv',sample[[ID,LABEL,'student_label','decision_source','sample_stratum']]);
    summary=dict(total=len(d),source_complete=rep['source_complete'],classified=int((~pending).sum()),pending=int(pending.sum()),label_counts=d.loc[~pending,LABEL].value_counts().to_dict(),decision_sources=d.decision_source.value_counts().to_dict(),qwen_valid=sum(x[1] for x in reviewed),qwen_failed=sum(1-x[1] for x in reviewed),all_candidates_have_label=not bool(pending.any()),validation_status='NOT independently validated on PROD; AI-assisted provisional labels',utc=datetime.now(timezone.utc).isoformat())
    dump(work/'PROD_FINAL_STATUS.json',summary);print(json.dumps(summary,indent=2));return summary

def evaluate_human(work,reviewed_csv):
    work=Path(work);h=read_csv(reviewed_csv);h=h.rename(columns={'human_label':LABEL});h=valid_labels(h);p=read_csv(work/'PROD_ALL_CLASSIFICATIONS_PROVISIONAL.csv');k=read_csv(work/'PROD_HUMAN_REVIEW_PRIVATE_KEY.csv')[[ID,'sample_stratum']];d=h[[ID,LABEL]].merge(k,on=ID,validate='1:1').merge(p[[ID,LABEL,'student_label']],on=ID,suffixes=('_human','_pipeline'),validate='1:1');assert len(d)==len(h)==len(k),'Complete every human audit row, with the original sample IDs'
    result={}
    for group,g in d.groupby('sample_stratum'):
        ok=g[LABEL+'_pipeline'].isin(CLASSES);result[group]={'n':len(g),'pending':int((~ok).sum()),'student':metrics(g[LABEL+'_human'],g.student_label),'pipeline_on_decided_only':metrics(g.loc[ok,LABEL+'_human'],g.loc[ok,LABEL+'_pipeline']) if ok.any() else None,'warning':'Targeted risk sample not representative; pending rows excluded from decided-only metrics.'}
    dump(work/'PROD_HUMAN_VALIDATION.json',result);print(json.dumps(result,indent=2));return result
