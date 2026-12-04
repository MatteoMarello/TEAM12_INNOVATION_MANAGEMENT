"""Team 12 — iterative active learning for domain adaptation of the student to the PROD candidate population.

Fixed sets (created once, never used for training):
  PROBE    8,000 random PROD families  -> routing workload / predicted-share diagnostics per round
  PRODEVAL 600 stratified PROD families (100 per QA stratum) -> agreement with the LLM teacher (NOT verified accuracy)
  ref_test 150 human-reviewed reference families -> independent-ish human check (reported every round, never used to choose)
Pool: 40,000 other random PROD families. Each round: score pool with the current student, select N diverse informative
families (uncertainty + OOD + rare CPC, k-means diversity on PatentSBERTa embeddings), label them with the logit teacher,
keep only labels the teacher is confident about (threshold chosen on ref_dev), retrain from the base encoder, evaluate.

python al.py init
python al.py round R      (R = 1, 2, ...; resumable: each step writes its outputs and is skipped if present)
"""
import os, sys, json, time, subprocess, glob, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import *
import student, ft

W = Path(os.environ.get('TEAM12_AL', '/content/al')); W.mkdir(parents=True, exist_ok=True)
WORK = Path('/content/team12_work'); BASE_MODEL0 = Path(os.environ.get('AL_BASE_MODEL', '/content/team12_student_v2/model'))
N_SELECT = int(os.environ.get('AL_N', '400'))
TEACHER = json.loads(os.environ.get('AL_TEACHER', '{"model":"Qwen/Qwen3-4B-Instruct-2507","quant":null,"fewshot":1,"bias":[0,0,0],"tau":0.0}'))


_P = {}
def prod():
    if 'd' in _P: return _P['d'], _P['E']
    d = read_csv(WORK / 'prod_texts.csv').fillna('')
    E = np.concatenate([np.load(p) for p in sorted(glob.glob(str(WORK / 'infer/sbert_dani_text/*.npy')))]).astype('float32')
    assert len(E) == len(d); _P['d'], _P['E'] = d, E; return d, E


def strata(d):
    c = d.cpc_codes.astype(str); has = lambda p: c.str.contains(re.escape(p)); new = ~d.retrieval_routes.str.contains('original_V2'); r = d.retrieval_routes
    heat = (has('F28D20') | has('Y02E60/14')) & ~(has('F01K') | has('H02J') | has('F03') | has('H01M') | has('F02C')); ren = has('Y02E70/30') & ~heat
    return pd.Series(np.select([new & heat, new & ren, new & r.str.contains('expanded_direct'), new & r.eq('expanded_broad_grid'), new, ~new],
                               ['S1_heat_no_elec', 'S2_storage_plus_renewables', 'S3_direct_other', 'S4_broad_grid_only', 'S5_keyword_only', 'S6_original_V2'], ''), index=d.index)


def init():
    if (W / 'sets.csv').exists(): print('sets exist'); return
    d, E = prod(); teacher, ref, _ = load_teachers()
    excl = set(read_csv(ROOT / 'data/test_original_texts.csv')[ID]) | set(ref[ID]) | set(teacher[ID])
    ok = ~d[ID].isin(excl) & d[ABSTRACT].str.strip().ne(''); d['stratum'] = strata(d)
    rng = np.random.default_rng(20261203)
    ev = pd.concat([g.sample(100, random_state=1) for _, g in d[ok].groupby('stratum')])
    rest = d[ok & ~d[ID].isin(ev[ID])]
    probe = rest.sample(8000, random_state=2); pool = rest[~rest[ID].isin(probe[ID])].sample(40000, random_state=3)
    s = pd.concat([ev.assign(set='prodeval'), probe.assign(set='probe'), pool.assign(set='pool')])[[ID, 'set', 'stratum']]
    s['stratum_N'] = s.stratum.map(d[ok].stratum.value_counts())
    save_csv(W / 'sets.csv', s); print(s.groupby(['set', 'stratum']).size())


def score(model_dir, ids, tag):
    f = W / f'scores_{tag}.csv'
    if f.exists(): return read_csv(f)
    from infer_gpu import FTStudent
    d, _ = prod(); x = d[d[ID].isin(ids)].reset_index(drop=True)
    S = FTStudent(model_dir); p = ft.softmax(S.logits(x), S.p['temperature'])
    out = pd.DataFrame({ID: x[ID], 'p_core': p[:, 0], 'p_enabling': p[:, 1], 'p_irrelevant': p[:, 2]}); out['p_rel'] = p[:, :2].sum(1)
    out['thr'] = S.p['relevance_thresholds']['0.95']; save_csv(f, out); return out


def bank(labels_ids):
    """Embeddings of everything the student has been trained on (teacher dev set + accepted AL labels)."""
    d, E = prod(); idx = pd.Series(np.arange(len(d)), index=d[ID])
    from sentence_transformers import SentenceTransformer
    import dani_baseline as DB
    sb = SentenceTransformer(DB.K.MODEL_ID, device='cuda').half(); sb.max_seq_length = 256
    teacher, ref, _ = load_teachers(); spl = read_csv('/content/team12_student/teacher_splits_ft.csv'); dev = teacher[teacher[ID].isin(spl[spl.split == 'dev'][ID])]
    TB = sb.encode(DB.text_for_nlp(dev).where(lambda s: s != '', dev[TITLE]).tolist(), batch_size=128, normalize_embeddings=True, convert_to_numpy=True).astype('float32')
    AL = E[idx.loc[[i for i in labels_ids if i in idx.index]].to_numpy()] if len(labels_ids) else np.zeros((0, E.shape[1]), 'float32')
    return np.concatenate([TB, AL])


def nearest(X, B):
    return np.concatenate([(X[i:i + 4096] @ B.T).max(1) for i in range(0, len(X), 4096)])


def select(R, sc, acc_ids):
    f = W / f'round{R}_selected.csv'
    if f.exists(): return read_csv(f)
    d, E = prod(); idx = pd.Series(np.arange(len(d)), index=d[ID]); sets = read_csv(W / 'sets.csv')
    pool = sets[(sets.set == 'pool') & ~sets[ID].isin(acc_ids)].merge(sc, on=ID)
    Xp = E[idx.loc[pool[ID]].to_numpy()]; Bk = bank(acc_ids); pool['near'] = nearest(Xp, Bk)
    teacher, _, _ = load_teachers(); cnt = pd.Series([x[:4] for s in teacher.cpc_codes for x in str(s).split('|') if x]).value_counts()
    cpc = d.set_index(ID).loc[pool[ID], 'cpc_codes'].to_numpy()
    pool['rare'] = [any(cnt.get(x[:4], 0) < 5 for x in str(s).split('|') if x) for s in cpc]
    t = pool.thr.iloc[0]
    unc = 1 - np.minimum(1, np.abs(pool.p_rel - t) / 0.35)  # 1 at the decision threshold
    ent = -(pool[['p_core', 'p_enabling', 'p_irrelevant']].clip(1e-6) * np.log(pool[['p_core', 'p_enabling', 'p_irrelevant']].clip(1e-6))).sum(1) / np.log(3)
    oodq = np.quantile(pool.near, 0.10)
    pool['score'] = unc + 0.5 * ent + 0.7 * (pool.near < oodq) + 0.3 * pool.rare
    cand = pool.sort_values('score', ascending=False).head(N_SELECT * 5).reset_index(drop=True)
    from sklearn.cluster import KMeans
    Xc = E[idx.loc[cand[ID]].to_numpy()]
    km = KMeans(n_clusters=N_SELECT, n_init=3, random_state=R).fit(Xc)
    cand['cluster'] = km.labels_
    sel = cand.sort_values('score', ascending=False).groupby('cluster').head(1)
    sel = sel.merge(d[[ID, TITLE, ABSTRACT, 'cpc_codes']], on=ID)
    save_csv(f, sel); print('selected', len(sel), sel.stratum.value_counts().to_dict(), 'mean near', round(sel.near.mean(), 3), 'pool near', round(pool.near.mean(), 3))
    return sel


def teach(inp, out):
    if not Path(out).exists():
        cmd = ['python', 'qwen_logit.py', '--input', str(inp), '--out', str(out), '--model', TEACHER['model'], '--fewshot', str(TEACHER['fewshot']), '--batch', '8']
        if TEACHER.get('quant'): cmd += ['--quant', TEACHER['quant']]
        subprocess.run(cmd, check=True, cwd=HERE, env=dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get('AL_TEACHER_GPU', '0')))
    r = read_csv(out); z = r[['z_core', 'z_enabling', 'z_irrelevant']].to_numpy() + np.array(TEACHER['bias'])
    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    r['t_label'] = CLASSES[p.argmax(1)]; rel = p[:, :2].sum(1); r['t_conf'] = np.maximum(rel, 1 - rel)  # binary (relevance) confidence
    return r


def evaluate(R, mdir):
    f = W / f'round{R}_eval.json'
    if f.exists(): return json.loads(f.read_text())
    sets = read_csv(W / 'sets.csv'); res = {'round': R}
    # PROBE workload
    sp = score(mdir, sets[sets.set == 'probe'][ID], f'r{R}_probe'); t = sp.thr.iloc[0]
    d, E = prod(); idx = pd.Series(np.arange(len(d)), index=d[ID])
    acc = accepted_ids(R)
    near = nearest(E[idx.loc[sp[ID]].to_numpy()], bank(acc)); q05 = 0.68
    res['probe'] = dict(n=len(sp), predicted_relevant_share=round(float((sp.p_rel >= t).mean()), 4),
                        uncertain_band_share=round(float(((sp.p_rel >= 0.13) & (sp.p_rel < 0.917)).mean()), 4),
                        ood_share_vs_training_bank=round(float((near < q05).mean()), 4),
                        routed_share=round(float((((sp.p_rel >= 0.13) & (sp.p_rel < 0.917)) | (near < q05)).mean()), 4))
    # PRODEVAL agreement with teacher (AI labels)
    ev = sets[sets.set == 'prodeval']; se = score(mdir, ev[ID], f'r{R}_prodeval').merge(ev, on=ID)
    te = teach(W / 'prodeval_input.csv', W / 'prodeval_teacher.csv'); se = se.merge(te[[ID, 't_label', 't_conf']], on=ID)
    se['s_label'] = np.where(se.p_rel >= t, np.where(se.p_core >= se.p_enabling, 'CORE', 'ENABLING'), 'IRRELEVANT')
    w = se.stratum_N / se.groupby('stratum')[ID].transform('count')
    agree = ((se.s_label != 'IRRELEVANT') == (se.t_label != 'IRRELEVANT'))
    res['prodeval_vs_teacher'] = dict(n=len(se), weighted_binary_agreement=round(float((w * agree).sum() / w.sum()), 4),
                                      by_stratum={k: dict(student_rel=round(float((g.s_label != 'IRRELEVANT').mean()), 3), teacher_rel=round(float((g.t_label != 'IRRELEVANT').mean()), 3),
                                                          agree=round(float(agree[g.index].mean()), 3)) for k, g in se.groupby('stratum')},
                                      note='agreement with the LLM teacher, not verified accuracy')
    # human reference (test half only) + teacher calibration split
    rs = read_csv(HERE + '/ref300_split.csv'); rt = rs[rs.ref_split == 'ref_test']; rd = rs[rs.ref_split == 'ref_dev']
    from infer_gpu import FTStudent
    S = FTStudent(mdir)
    for name, x in (('ref_test_human', rt), ('ref_dev_human', rd), ('teacher_cal_AI', None)):
        if x is None:
            teacher, ref, _ = load_teachers(); spl = read_csv('/content/team12_student/teacher_splits_ft.csv'); x = teacher[teacher[ID].isin(spl[spl.split == 'calibration'][ID])]
        p = ft.softmax(S.logits(x), S.p['temperature']); pr = np.where(p[:, :2].sum(1) >= S.p['relevance_thresholds']['0.95'], CLASSES[p[:, :2].argmax(1)], 'IRRELEVANT')
        m = metrics(x[LABEL], pr); res[name] = {k: round(m[k], 4) for k in ('accuracy', 'macro_f1', 'binary_precision', 'binary_recall', 'binary_f1')} | {'confusion': m['confusion']}
    dump(f, res); print(json.dumps(res, indent=1)); return res


def accepted_ids(R):
    ids = []
    for r in range(1, R + 1):
        f = W / f'round{r}_accepted.csv'
        if f.exists(): ids += read_csv(f)[ID].tolist()
    return ids


def round_(R):
    sets = read_csv(W / 'sets.csv')
    d, _ = prod()
    if not (W / 'prodeval_input.csv').exists():
        save_csv(W / 'prodeval_input.csv', d[d[ID].isin(sets[sets.set == 'prodeval'][ID])][[ID, TITLE, ABSTRACT, 'cpc_codes']])
    prev = BASE_MODEL0 if R == 1 else W / f'round{R - 1}/model'
    if R == 1: evaluate(0, BASE_MODEL0)
    acc = accepted_ids(R - 1)
    sc = score(prev, sets[(sets.set == 'pool') & ~sets[ID].isin(acc)][ID], f'r{R - 1}_pool')
    sel = select(R, sc, acc)
    t = teach(W / f'round{R}_selected.csv', W / f'round{R}_teacher.csv')
    s = sel.merge(t[[ID, 't_label', 't_conf']], on=ID)
    a = s[s.t_conf >= TEACHER['tau']].rename(columns={'t_label': LABEL})
    if not (W / f'round{R}_accepted.csv').exists():
        save_csv(W / f'round{R}_accepted.csv', a[[ID, TITLE, ABSTRACT, 'cpc_codes', LABEL, 'stratum', 't_conf']]); print('accepted', len(a), 'of', len(s), a[LABEL].value_counts().to_dict())
    allacc = pd.concat([read_csv(W / f'round{r}_accepted.csv') for r in range(1, R + 1)], ignore_index=True)
    save_csv(W / f'extra_upto_round{R}.csv', allacc)
    out = W / f'round{R}'
    if not (out / 'model/team12_params.json').exists():
        env = dict(os.environ, TEAM12_OUT=str(out))
        subprocess.run(['python', 'ft.py', '--stage', 'final', '--model', 'patentsberta_ft_cpc', '--extra', str(W / f'extra_upto_round{R}.csv')], check=True, cwd=HERE, env=env)
    evaluate(R, out / 'model')


if __name__ == '__main__':
    if sys.argv[1] == 'init': init()
    elif sys.argv[1] == 'round': round_(int(sys.argv[2]))
    elif sys.argv[1] == 'eval': evaluate(int(sys.argv[2]), Path(sys.argv[3]))
