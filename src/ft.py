"""Team 12 — student model comparison and final training (run on Colab T4).

Usage (from the pipeline folder):  python ft.py --stage cv     # comparison, grouped 5-fold CV on dev split
                                   python ft.py --stage final  # train winner on dev, calibrate on cal, diagnose ref300
Labels are AI teacher labels (weak supervision). ref300 is used ONLY as a final diagnostic, never for selection.
"""
import argparse, json, os, sys, time, math, random, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import student
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

OUT = Path(os.environ.get('TEAM12_OUT', '/content/team12_student'))
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / 'ft_log.jsonl'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
CIDX = {c: i for i, c in enumerate(CLASSES)}


def log(**k):
    k['utc'] = time.strftime('%Y-%m-%dT%H:%M:%S'); print(json.dumps(k, default=str), flush=True)
    with open(LOG, 'a') as f: f.write(json.dumps(k, default=str) + '\n')


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def cpc_groups(s, k=12):
    seen = []
    for x in str(s).split('|'):
        x = re.sub(r'\s+', '', x).upper()
        if x and x not in seen: seen.append(x)
    return ' '.join(seen[:k])


def model_text(d, with_cpc):
    t = d[TITLE].astype(str).str.strip() + '. ' + d[ABSTRACT].astype(str).str.strip()
    if with_cpc: t = t + ' [CPC] ' + d['cpc_codes'].map(cpc_groups)
    return t.tolist()


def cpc_tokens(s):
    out = []
    for x in str(s).split('|'):
        x = re.sub(r'\s+', '', x).upper()
        if x: out += ['S_' + x[:3], 'C_' + x[:4], 'G_' + x.split('/')[0], 'F_' + x.replace('/', '_')]
    return ' '.join(sorted(set(out)))


# ---------------- models ----------------
def tfidf_fit_predict(dtr, ytr, dte):
    X = lambda d: d.assign(text=texts(d), cpc_tok=d.cpc_codes.map(cpc_tokens))
    m = make_pipeline(ColumnTransformer([
        ('w', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=80000, sublinear_tf=True), 'text'),
        ('c', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, max_features=80000, sublinear_tf=True), 'text'),
        ('p', TfidfVectorizer(token_pattern=r'\S+', lowercase=False, sublinear_tf=True), 'cpc_tok')]),
        LogisticRegression(C=1.0, max_iter=3000, class_weight='balanced'))
    m.fit(X(dtr), ytr); p = m.predict_proba(X(dte))
    return p[:, [list(m.classes_).index(c) for c in CLASSES]], m


_SB = {}
def sbert_lr_fit_predict(dtr, ytr, dte, name='AI-Growth-Lab/PatentSBERTa'):
    from sentence_transformers import SentenceTransformer
    if name not in _SB: _SB[name] = SentenceTransformer(name, device=DEV); _SB[name].max_seq_length = 384
    enc = lambda d: _SB[name].encode(model_text(d, False), batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    m = LogisticRegression(C=4.0, max_iter=3000, class_weight='balanced').fit(enc(dtr), ytr); p = m.predict_proba(enc(dte))
    return p[:, [list(m.classes_).index(c) for c in CLASSES]], m


class FT:
    """Full fine-tuning of a pretrained encoder with a classification head (weighted CE)."""
    def __init__(self, name, with_cpc=True, epochs=4, lr=3e-5, bs=16, max_len=384, seed=SEED, revision=None):
        self.__dict__.update(locals()); del self.__dict__['self']

    def _batches(self, txt, y=None, shuffle=False, bs=None):
        idx = np.arange(len(txt))
        if shuffle: np.random.shuffle(idx)
        bs = bs or self.bs
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            enc = self.tok([txt[i] for i in b], truncation=True, max_length=self.max_len, padding=True, return_tensors='pt')
            enc = {k: v.to(DEV) for k, v in enc.items()}
            yield enc, (torch.tensor([CIDX[y[i]] for i in b], device=DEV) if y is not None else None)

    def fit(self, d, y):
        seed_all(self.seed)
        self.tok = AutoTokenizer.from_pretrained(self.name, revision=self.revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.name, num_labels=3, revision=self.revision).to(DEV)
        txt = model_text(d, self.with_cpc); y = np.asarray(y)
        cnt = np.array([(y == c).sum() for c in CLASSES], dtype=float); w = torch.tensor((len(y) / (3 * cnt)) ** 0.5, dtype=torch.float, device=DEV)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        steps = self.epochs * math.ceil(len(txt) / self.bs); sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
        scaler = torch.amp.GradScaler(enabled=DEV == 'cuda'); lossf = torch.nn.CrossEntropyLoss(weight=w)
        self.model.train(); t = time.time()
        for ep in range(self.epochs):
            tot = 0
            for enc, yy in self._batches(txt, y, shuffle=True):
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=DEV == 'cuda'):
                    loss = lossf(self.model(**enc).logits.float(), yy)
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step(); tot += loss.item()
            log(event='epoch', model=self.name, epoch=ep, loss=tot, seconds=round(time.time() - t, 1))
        return self

    @torch.no_grad()
    def logits(self, d):
        self.model.eval(); txt = model_text(d, self.with_cpc); out = []
        for enc, _ in self._batches(txt, bs=64):
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=DEV == 'cuda'):
                out.append(self.model(**enc).logits.float().cpu().numpy())
        return np.concatenate(out)

    def save(self, path):
        self.model.save_pretrained(path); self.tok.save_pretrained(path)


def softmax(z, t=1.0):
    z = z / t; z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def attach_cpc(ref):
    if 'cpc_codes' in ref: return ref
    x = read_csv(ROOT / 'data/test_original_texts.csv')[[ID, 'cpc_codes']]
    return ref.merge(x, on=ID, how='left', validate='1:1').fillna({'cpc_codes': ''})


def short(r): return {k: round(r[k], 4) for k in ['accuracy', 'macro_f1', 'binary_precision', 'binary_recall', 'binary_f1', 'binary_f2']}


CANDIDATES = {
    'tfidf_lr_cpc': None,
    'patentsberta_frozen_lr': 'frozen',
    'patentsberta_ft_cpc': dict(name='AI-Growth-Lab/PatentSBERTa', with_cpc=True),
    'patentsberta_ft_text': dict(name='AI-Growth-Lab/PatentSBERTa', with_cpc=False),
    'deberta_v3_base_ft_cpc': dict(name='microsoft/deberta-v3-base', with_cpc=True, lr=2e-5),
}


def stage_cv(only=None, folds=5):
    teacher, ref, origin = load_teachers(); ref = attach_cpc(ref); d, tr, sel, cal = student.split_teacher(teacher, ref)
    dev = np.concatenate([tr, sel]); dd = d.iloc[dev].reset_index(drop=True); y = dd[LABEL].to_numpy()
    cv = list(StratifiedGroupKFold(folds, shuffle=True, random_state=7).split(dd, y, dd.text_hash))
    log(event='cv_start', origin=origin, eligible=len(d), dev=len(dev), cal=len(cal), device=DEV,
        gpu=torch.cuda.get_device_name(0) if DEV == 'cuda' else None)
    for name, cfg in CANDIDATES.items():
        if only and name not in only: continue
        f = OUT / f'cv_{name}.npz'
        if f.exists(): log(event='cv_skip_done', model=name); continue
        P = np.zeros((len(dd), 3)); t = time.time()
        for k, (a, b) in enumerate(cv):
            if cfg is None: P[b], _ = tfidf_fit_predict(dd.iloc[a], y[a], dd.iloc[b])
            elif cfg == 'frozen': P[b], _ = sbert_lr_fit_predict(dd.iloc[a], y[a], dd.iloc[b])
            else:
                m = FT(**cfg).fit(dd.iloc[a], y[a]); P[b] = softmax(m.logits(dd.iloc[b])); del m; torch.cuda.empty_cache()
            log(event='fold', model=name, fold=k, fold_metrics=short(metrics(y[b], CLASSES[P[b].argmax(1)])))
        np.savez(f, P=P, ids=dd[ID].to_numpy())
        r = metrics(y, CLASSES[P.argmax(1)]); log(event='cv_result', model=name, seconds=round(time.time() - t), **short(r), confusion=r['confusion'])


def stage_final(name, extra=None, extra_copies=2):
    cfg = CANDIDATES[name]; assert isinstance(cfg, dict)
    teacher, ref, origin = load_teachers(); ref = attach_cpc(ref); d, tr, sel, cal = student.split_teacher(teacher, ref)
    dev = np.concatenate([tr, sel]); y = d[LABEL].to_numpy()
    fitd, fity = d.iloc[dev], y[dev]
    if extra:  # domain-adaptation labels (local Qwen on a stratified PROD sample); never used for calibration/evaluation
        x = valid_labels(read_csv(extra)).fillna('')
        assert not set(x[ID]) & set(d.iloc[cal][ID]) and not set(x[ID]) & set(ref[ID])
        xr = pd.concat([x] * extra_copies, ignore_index=True)
        fitd = pd.concat([fitd[[ID, TITLE, ABSTRACT, 'cpc_codes']], xr[[ID, TITLE, ABSTRACT, 'cpc_codes']]], ignore_index=True)
        fity = np.r_[fity, xr[LABEL].to_numpy()]; origin = origin + f'+qwen_prod_sample({len(x)}x{extra_copies})'
        log(event='extra_labels', n=len(x), counts=x[LABEL].value_counts().to_dict())
    m = FT(**cfg).fit(fitd, fity)
    zc = m.logits(d.iloc[cal]); yc = y[cal]
    from scipy.optimize import minimize_scalar
    from sklearn.metrics import log_loss
    T = float(minimize_scalar(lambda t: log_loss(yc, softmax(zc, t), labels=CLASSES), bounds=(0.3, 5), method='bounded').x)
    pc = softmax(zc, T); rel = pc[:, :2].sum(1); isrel = yc != 'IRRELEVANT'
    # Relevance thresholds for several teacher-recall targets on the calibration split (teacher labels, not truth).
    thr = {}
    for target in (0.90, 0.95, 0.97):
        cand = [(((rel >= t) & isrel).sum() / max(1, (rel >= t).sum()), t) for t in np.unique(np.r_[0, rel, 1]) if ((rel >= t) & isrel).sum() / isrel.sum() >= target]
        thr[str(target)] = float(max(cand)[1])
    def decide(p, t): return np.where(p[:, :2].sum(1) >= t, CLASSES[p[:, :2].argmax(1)], 'IRRELEVANT')
    calrep = {k: short(metrics(yc, decide(pc, t))) for k, t in thr.items()}; calrep['argmax'] = short(metrics(yc, CLASSES[pc.argmax(1)]))
    zr = m.logits(ref); pr = softmax(zr, T)
    refrep = {k: metrics(ref[LABEL], decide(pr, t)) for k, t in thr.items()}; refrep['argmax'] = metrics(ref[LABEL], CLASSES[pr.argmax(1)])
    mdir = OUT / 'model'; m.save(mdir)
    params = dict(model_key=name, base_model=cfg['name'], with_cpc=cfg.get('with_cpc', True), max_len=m.max_len, temperature=T, relevance_thresholds=thr,
                  default_threshold_key='0.95', classes=CLASSES.tolist(), teacher_origin=origin, train_n=len(fity), cal_n=len(cal),
                  label_note='Teacher labels = AI (GPT/Claude/Codex) supervision; thresholds calibrated against teacher labels, not human truth.')
    dump(mdir / 'team12_params.json', params)
    save_csv(OUT / 'reference300_diagnostic_ft.csv', ref[[ID, LABEL]].assign(p_core=pr[:, 0], p_enabling=pr[:, 1], p_irrelevant=pr[:, 2], pred_095=decide(pr, thr['0.95'])))
    save_csv(OUT / 'teacher_splits_ft.csv', pd.concat([d.iloc[ix][[ID, LABEL, 'text_hash', 'teacher_source']].assign(split=s) for s, ix in [('dev', dev), ('calibration', cal)]]))
    np.save(OUT / 'cal_logits.npy', zc)
    rep = dict(model=name, params=params, calibration=calrep, reference300_diagnostic={k: short(v) | {'confusion': v['confusion']} for k, v in refrep.items()},
               warning='ref300 is a historical, non-independent diagnostic (rulebook overlap); not used for selection or calibration.')
    dump(OUT / 'final_training_report.json', rep); log(event='final', **rep)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True); ap.add_argument('--only', nargs='*'); ap.add_argument('--model'); ap.add_argument('--extra')
    a = ap.parse_args()
    if a.stage == 'cv': stage_cv(a.only)
    else: stage_final(a.model, a.extra)
