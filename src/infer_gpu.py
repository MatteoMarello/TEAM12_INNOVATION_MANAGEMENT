"""Team 12 — student inference for the full PROD candidate set (GPU if available; Colab T4 used in practice).

Steps (all resumable, chunk checkpoints under WORK/infer/):
 1. fine-tuned student (from Colab) -> temperature-scaled class probabilities
 2. second, independent TF-IDF+LR student trained on the same dev split -> disagreement signal
 3. frozen PatentSBERTa embedding (Dani's English text, 256 tokens) -> (a) Dani's anchor rule replicated on the same
    IDs/texts (baseline comparison), (b) nearest-teacher cosine as an out-of-distribution signal
 4. routing flags for the local Qwen reviewer (decided later from measured budget)
"""
import os, sys, json, time, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import *
import torch
import student, ft, dani_baseline as DB
from transformers import AutoTokenizer, AutoModelForSequenceClassification

WORK = Path(os.environ.get('TEAM12_WORK', '/content/team12_work'))
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
INF = WORK / 'infer'; INF.mkdir(parents=True, exist_ok=True)


def chunked(name, d, fn, size=2000):
    out = []
    cdir = INF / name; cdir.mkdir(exist_ok=True)
    for s in range(0, len(d), size):
        p = cdir / f'{s:07d}.npy'
        if p.exists(): a = np.load(p)
        else:
            t = time.time(); a = fn(d.iloc[s:s + size]); np.save(str(p) + '.tmp.npy', a); os.replace(str(p) + '.tmp.npy', p)
            print(name, s + len(a), '/', len(d), f'{len(a) / (time.time() - t):.1f} rows/s', flush=True)
        assert len(a) == min(size, len(d) - s); out.append(a)
    return np.concatenate(out)


class FTStudent:
    def __init__(self, mdir):
        self.p = json.loads((Path(mdir) / 'team12_params.json').read_text())
        self.tok = AutoTokenizer.from_pretrained(mdir); self.m = AutoModelForSequenceClassification.from_pretrained(mdir).to(DEV).eval()
        if DEV == 'cuda': self.m.half()

    @torch.inference_mode()
    def logits(self, d, bs=64):
        txt = ft.model_text(d, self.p['with_cpc']); order = np.argsort([len(t) for t in txt]); out = np.zeros((len(txt), 3), 'float32')
        for s in range(0, len(txt), bs):
            b = order[s:s + bs]
            enc = self.tok([txt[i] for i in b], truncation=True, max_length=self.p['max_len'], padding=True, return_tensors='pt').to(DEV)
            out[b] = self.m(**enc).logits.float().cpu().numpy()
        return out


def main(prod_csv, model_dir):
    d = read_csv(prod_csv).fillna('')
    for c in (TITLE, ABSTRACT, 'cpc_codes', 'title_language', 'abstract_language'): d[c] = d[c].astype(str)
    teacher, ref, origin = load_teachers(); ref = ft.attach_cpc(ref); dt, tr, sel, cal = student.split_teacher(teacher, ref)
    dev = np.concatenate([tr, sel])
    # 1 fine-tuned student
    S = FTStudent(model_dir); P = S.p
    z = chunked('ft_logits', d, S.logits)
    p = ft.softmax(z, P['temperature'])
    # 2 TF-IDF student on identical dev split (same features as in CV)
    _, tfm = ft.tfidf_fit_predict(dt.iloc[dev], dt[LABEL].to_numpy()[dev], dt.iloc[cal])
    def tfp(x):
        p_ = tfm.predict_proba(x.assign(text=texts(x), cpc_tok=x.cpc_codes.map(ft.cpc_tokens))); return p_[:, [list(tfm.classes_).index(c) for c in CLASSES]].astype('float32')
    ptf = chunked('tfidf_proba', d, tfp, size=10000)
    # 3 frozen PatentSBERTa embeddings on Dani's English text (256 tokens, as in Dani's notebook)
    from sentence_transformers import SentenceTransformer
    sb = SentenceTransformer(DB.K.MODEL_ID, device=DEV); sb.max_seq_length = DB.K.MAX_SEQ_LENGTH
    if DEV == 'cuda': sb.half()  # fp16 on T4 (fp32 measured at only 64 rows/s); first 16k rows were embedded in fp32
    dtxt, dstage = DB.stages(d)
    enc = lambda x: sb.encode(DB.text_for_nlp(x).where(lambda s: s != '', x[TITLE]).tolist(), batch_size=128, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype('float32')
    E = chunked('sbert_dani_text', d, enc)
    A = {k: sb.encode(v, normalize_embeddings=True) for k, v in [('phys', DB.K.ANCHORS_PHYSICAL_PLANT), ('soft', DB.K.ANCHORS_GRID_SOFTWARE), ('neg', DB.K.ANCHORS_OUT_OF_SCOPE)]}
    sc = {k: (E @ v.T).max(1) for k, v in A.items()}
    dani_sel = DB.decide(dstage.to_numpy(), sc)
    # teacher bank (dev only) for nearest-neighbour similarity
    TB = enc(dt.iloc[dev]); TC = enc(dt.iloc[cal])
    near = np.concatenate([(E[i:i + 4096] @ TB.T).max(1) for i in range(0, len(E), 4096)])
    near_cal = (TC @ TB.T).max(1)
    np.save(INF / 'near_cal.npy', near_cal)
    out = d[[ID, 'retrieval_routes', 'representative_appln_id', 'family_earliest_filing_year', 'title_language', 'abstract_language', 'cpc_codes']].copy()
    out['p_core'], out['p_enabling'], out['p_irrelevant'] = p[:, 0], p[:, 1], p[:, 2]
    out['p_relevant'] = p[:, :2].sum(1)
    out['tfidf_p_relevant'] = ptf[:, :2].sum(1); out['tfidf_label'] = CLASSES[ptf.argmax(1)]
    out['nearest_teacher_cos'] = near
    out['dani_stage'] = dstage.to_numpy(); out['dani_selected'] = dani_sel
    out['dani_sim_phys'], out['dani_sim_soft'], out['dani_sim_neg'] = sc['phys'], sc['soft'], sc['neg']
    save_csv(INF / 'student_scores.csv', out)
    dump(INF / 'student_scores_manifest.json', dict(n=len(out), prod_sha256=sha(prod_csv), model_params=P, teacher_origin=origin,
                                                     ood_q05_cal=float(np.quantile(near_cal, .05)), utc=time.strftime('%Y-%m-%dT%H:%M:%S')))
    print('DONE', len(out), flush=True)


if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
