"""Team 12 — routing, decision assembly and exports (CPU; runs on Colab after infer_gpu.py).

python assemble.py route   -> writes qwen_queue.csv (prioritised) + routing report
python assemble.py export  -> merges student + reused labels + Qwen reviews into the provisional master and exports
Decisions are AI-assisted and provisional. Nothing is silently dropped: every candidate family has one row.
"""
import os, sys, json, sqlite3, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import *
import student, ft, review

WORK = Path(os.environ.get('TEAM12_WORK', '/content/team12_work')); INF = WORK / 'infer'; OUTD = WORK / 'final'; OUTD.mkdir(parents=True, exist_ok=True)
MODEL = Path(os.environ.get('TEAM12_MODEL', '/content/team12_student/model'))
QWEN_DIR = Path(os.environ.get('TEAM12_QWEN', '/content/qwen_prod'))
RNG = np.random.default_rng(SEED)


def load():
    d = read_csv(WORK / 'prod_texts.csv').fillna('')
    s = read_csv(INF / 'student_scores.csv')
    d = d.merge(s.drop(columns=[c for c in ('retrieval_routes', 'representative_appln_id', 'family_earliest_filing_year', 'title_language', 'abstract_language', 'cpc_codes') if c in s]), on=ID, validate='1:1')
    P = json.loads((MODEL / 'team12_params.json').read_text()); man = json.loads((INF / 'student_scores_manifest.json').read_text())
    return d, P, man


def cal_band(P):
    """Uncertainty band from the calibration split (teacher labels): below lo the student is very rarely
    teacher-relevant; above hi it is very rarely teacher-irrelevant."""
    teacher, ref, _ = load_teachers(); dt, tr, sel, cal = student.split_teacher(teacher, ref)
    z = np.load(MODEL.parent / 'cal_logits.npy'); p = ft.softmax(z, P['temperature']); rel = p[:, :2].sum(1); y = dt[LABEL].to_numpy()[cal] != 'IRRELEVANT'
    lo = P['relevance_thresholds']['0.97']  # admits >=97% of teacher-relevant calibration cases
    # hi: smallest t with teacher precision >= 0.95 among cases scoring >= t
    hi = next((float(t) for t in np.sort(np.unique(rel)) if y[rel >= t].mean() >= 0.95), 0.99)
    return float(lo), float(max(hi, P['relevance_thresholds']['0.95'])), dict(n_cal=len(y), cal_rel_rate=float(y.mean()))


def reuse_table():
    """Prior labels usable only when normalised title+abstract AND CPC set are identical (handoff rule).
    Human-reviewed reference labels take priority over AI teacher labels."""
    teacher, ref, _ = load_teachers(); ref = ft.attach_cpc(ref)
    t = teacher[[ID, TITLE, ABSTRACT, 'cpc_codes', LABEL, 'teacher_source']].copy()
    r = ref[[ID, TITLE, ABSTRACT, 'cpc_codes', LABEL]].assign(teacher_source='human_reviewed_reference300')
    allp = pd.concat([r, t[~t[ID].isin(r[ID])]], ignore_index=True)
    allp['fp'] = fingerprint(allp); allp['cpcn'] = allp.cpc_codes.map(student.cpc_norm)
    return allp.set_index(ID)


def route(budget=None):
    d, P, man = load(); t = P['relevance_thresholds']['0.95']; lo, hi, calinfo = cal_band(P)
    rel = d.p_relevant.to_numpy(); pred = np.where(rel >= t, np.where(d.p_core >= d.p_enabling, 'CORE', 'ENABLING'), 'IRRELEVANT')
    prior = reuse_table(); fp = np.array(fingerprint(d)); cp = d.cpc_codes.map(student.cpc_norm).to_numpy()
    has_prior = d[ID].isin(prior.index).to_numpy()
    same = np.array([h and prior.at[i, 'fp'] == f and prior.at[i, 'cpcn'] == c for i, f, c, h in zip(d[ID], fp, cp, has_prior)])
    prior_label = np.array([prior.at[i, LABEL] if h else '' for i, h in zip(d[ID], has_prior)])
    missing_both = d[TITLE].str.strip().eq('').to_numpy() & d[ABSTRACT].str.strip().eq('').to_numpy()
    teacher_subclasses = pd.Series([x[:4] for s in prior.cpc_codes for x in str(s).split('|') if x]).value_counts()
    rare = np.array([any(teacher_subclasses.get(x[:4], 0) < 5 for x in s.split('|') if x) for s in d.cpc_codes])
    ood_thr = man['ood_q05_cal']
    flags = {
        'uncertain_band': (rel >= lo) & (rel < hi),
        'model_disagreement': (d.tfidf_p_relevant.to_numpy() >= .5) != (rel >= t),
        'ood_low_similarity': d.nearest_teacher_cos.to_numpy() < ood_thr,
        'rare_cpc_subclass': rare,
        'non_english': ~d.abstract_language.str.lower().eq('en').to_numpy(),
        'missing_abstract': d[ABSTRACT].str.strip().eq('').to_numpy(),
        'prior_label_conflict': has_prior & ~same & (prior_label != '') & ((prior_label != 'IRRELEVANT') != (pred != 'IRRELEVANT')),
        'dani_disagreement': d.dani_selected.astype(bool).to_numpy() != (pred != 'IRRELEVANT'),
    }
    auto = ~same & ~missing_both
    audit = auto & (RNG.random(len(d)) < 0.01)  # 1% random audit of automatic decisions, both directions
    flags['random_audit_1pct'] = audit
    anyflag = np.logical_or.reduce([v for k, v in flags.items()]) & auto
    # Expected-benefit priority: closeness to threshold dominates; audits always kept (needed for error estimates)
    closeness = 1 - np.minimum(1, np.abs(rel - t) / 0.5)
    prio = (3 * flags['uncertain_band'] + 2 * flags['model_disagreement'] + 2 * flags['prior_label_conflict'] + 1.5 * flags['dani_disagreement'] * (rel >= lo)
            + 1.0 * flags['ood_low_similarity'] * (rel >= 0.05) + 0.5 * flags['rare_cpc_subclass'] * (rel >= 0.05) + 1.0 * (flags['non_english'] | flags['missing_abstract']) + closeness + 10 * audit)
    d = d.assign(student_label=pred, prior_label=prior_label, prior_reusable=same, review_flagged=anyflag, review_priority=np.round(prio, 4),
                 review_reasons=['|'.join(k for k, v in flags.items() if v[i]) for i in range(len(d))])
    q = d[anyflag].sort_values(['review_priority', ID], ascending=[False, True])
    save_csv(WORK / 'student_routed.csv', d.drop(columns=[TITLE, ABSTRACT]))
    save_csv(WORK / 'qwen_queue.csv', q[[ID, TITLE, ABSTRACT, 'cpc_codes', 'review_priority', 'review_reasons', 'p_relevant', 'student_label']])
    rep = dict(threshold=t, band=[lo, hi], cal=calinfo, ood_threshold=ood_thr, n=len(d), reusable=int(same.sum()), missing_both=int(missing_both.sum()),
               flagged=int(anyflag.sum()), flag_counts={k: int((v & auto).sum()) for k, v in flags.items()},
               student_label_counts=pd.Series(pred[auto]).value_counts().to_dict(), utc=time.strftime('%Y-%m-%dT%H:%M:%S'))
    dump(WORK / 'routing_report.json', rep); print(json.dumps(rep, indent=1)); return rep


def export(qwen_role):
    """qwen_role: 'override' (Qwen decision replaces student on reviewed cases) or 'flag' (student kept; Qwen disagreement -> needs human review).
    The role is chosen from the measured Qwen-vs-student comparison, not assumed."""
    d = read_csv(WORK / 'student_routed.csv'); txt = read_csv(WORK / 'prod_texts.csv')[[ID, TITLE, ABSTRACT]]
    d = d.merge(txt, on=ID, validate='1:1')
    d['final_label'] = d.student_label; d['decision_source'] = 'student_patentsberta_ft'; d['needs_human_review'] = False
    m = d.prior_reusable.astype(bool); d.loc[m, 'final_label'] = d.loc[m, 'prior_label']
    d.loc[m, 'decision_source'] = 'reused_prior_label_identical_evidence'
    mb = d[TITLE].str.strip().eq('') & d[ABSTRACT].str.strip().eq('')
    d.loc[mb, ['final_label', 'decision_source']] = ['', 'PENDING_EVIDENCE']
    d['qwen_label'] = ''; d['qwen_valid'] = ''; d['qwen_rule'] = ''; d['qwen_segment'] = ''; d['qwen_evidence'] = ''; d['qwen_reason'] = ''
    db = QWEN_DIR / 'qwen_checkpoint.sqlite'
    if db.exists():
        con = sqlite3.connect(db); rows = con.execute('SELECT id,valid,payload FROM reviews').fetchall(); con.close()
        idx = {i: k for k, i in enumerate(d[ID])}
        for i, ok, pl in rows:
            k = idx.get(i)
            if k is None: continue
            d.at[k, 'qwen_valid'] = str(ok)
            if ok:
                v = json.loads(pl); d.at[k, 'qwen_label'] = v['label']; d.at[k, 'qwen_rule'] = v['primary_rule']; d.at[k, 'qwen_segment'] = v['technology_segment']
                d.at[k, 'qwen_evidence'] = v['evidence_excerpt']; d.at[k, 'qwen_reason'] = v['reason']
        rv = d.qwen_label.ne('') & ~m & ~mb
        disagree_bin = rv & ((d.qwen_label != 'IRRELEVANT') != (d.student_label != 'IRRELEVANT'))
        if qwen_role == 'override':
            d.loc[rv, 'final_label'] = d.loc[rv, 'qwen_label']; d.loc[rv, 'decision_source'] = 'local_qwen_review'
        else:
            d.loc[rv, 'decision_source'] = 'student_qwen_checked'
        d.loc[disagree_bin, 'needs_human_review'] = True
        d.loc[d.qwen_valid.eq('0') & ~m, 'needs_human_review'] = True
    d.loc[d.review_flagged.astype(bool) & d.qwen_label.eq('') & ~m & ~mb, 'decision_source'] = d.loc[d.review_flagged.astype(bool) & d.qwen_label.eq('') & ~m & ~mb, 'decision_source'] + '_flagged_unreviewed'
    # Distribution-shift strata (measured 3 Dec 2026): S1 = new heat-storage CPC families with no electrical CPC.
    # The teacher set contains 1 such example; the student predicts 56% relevant there, the local-Qwen sample ~6%.
    c = d.cpc_codes.astype(str); has = lambda p: c.str.contains(re.escape(p)); new = ~d.retrieval_routes.str.contains('original_V2')
    heat = (has('F28D20') | has('Y02E60/14')) & ~(has('F01K') | has('H02J') | has('F03') | has('H01M') | has('F02C'))
    ren = has('Y02E70/30') & ~heat; r = d.retrieval_routes
    d['qa_stratum'] = np.select([new & heat, new & ren, new & r.str.contains('expanded_direct'), new & r.eq('expanded_broad_grid'), new, ~new],
                                ['S1_new_heat_storage_no_electric_cpc', 'S2_new_storage_plus_renewables_Y02E70_30', 'S3_new_direct_other', 'S4_new_broad_grid_only', 'S5_new_keyword_only', 'S6_original_V2_base'], '')
    HI = float(os.environ.get('TEAM12_HIGH_CONF', '0.9168'))
    d['scope_risk'] = np.where(d.qa_stratum.str.startswith('S1'), 'high_unsupervised_heat_only', np.where(d.nearest_teacher_cos < 0.68, 'ood_low_similarity', ''))
    pos = d.final_label.isin(['CORE', 'ENABLING'])
    d['include_in_primary'] = pos & ~(d.qa_stratum.str.startswith('S1') & (d.p_relevant < HI) & ~d.decision_source.str.startswith('reused'))
    d.loc[pos & ~d.include_in_primary, 'needs_human_review'] = True
    d['validation_status'] = 'AI-assisted provisional; not independently human-validated on PROD'
    cols = [ID, 'final_label', 'decision_source', 'needs_human_review', 'p_core', 'p_enabling', 'p_irrelevant', 'p_relevant', 'student_label', 'tfidf_p_relevant', 'prior_label',
            'qwen_label', 'qwen_valid', 'qwen_rule', 'qwen_segment', 'qwen_evidence', 'qwen_reason', 'review_flagged', 'review_reasons', 'review_priority',
            'nearest_teacher_cos', 'dani_stage', 'dani_selected', 'retrieval_routes', 'representative_appln_id', 'family_earliest_filing_year',
            'title_language', 'abstract_language', 'cpc_codes', 'qa_stratum', 'scope_risk', 'include_in_primary', TITLE, ABSTRACT, 'validation_status']
    d = d[cols]; assert d[ID].is_unique
    save_csv(OUTD / 'PROD_ALL_CLASSIFICATIONS_PROVISIONAL.csv', d)
    save_csv(OUTD / 'PROD_RELEVANT_CORE_ENABLING_PRIMARY.csv', d[d.include_in_primary.astype(bool)])
    save_csv(OUTD / 'PROD_CORE_ONLY_PRIMARY.csv', d[d.include_in_primary.astype(bool) & d.final_label.eq('CORE')])
    save_csv(OUTD / 'PROD_RELEVANT_CORE_ENABLING_ALL_PROVISIONAL.csv', d[d.final_label.isin(['CORE', 'ENABLING'])])
    save_csv(OUTD / 'PROD_PENDING_OR_HUMAN_REVIEW.csv', d[d.final_label.eq('') | d.needs_human_review.astype(bool)])
    # Blind human validation sample from PROD (never used for training/tuning): 150 simple random + 100 targeted, stratified separately.
    pool = d[~d.decision_source.str.startswith('reused') & d.final_label.ne('')]
    rnd = pool.sample(n=min(150, len(pool)), random_state=2027); rest = pool[~pool[ID].isin(rnd[ID])]
    take = lambda x, k: x.sample(n=min(25, len(x)), random_state=k)
    tgt = pd.concat([take(rest[rest.final_label.ne('IRRELEVANT') & (rest.p_relevant < .7)], 1),
                     take(rest[(rest.final_label == 'IRRELEVANT') & (rest.p_relevant > .2)], 2),
                     take(rest[rest.nearest_teacher_cos < rest.nearest_teacher_cos.quantile(.05)], 3),
                     take(rest[rest.dani_selected.astype(bool) != rest.final_label.ne('IRRELEVANT')], 4)]).drop_duplicates(ID)
    s = pd.concat([rnd.assign(sample_stratum='simple_random'), tgt.assign(sample_stratum='targeted_risk')]).sample(frac=1, random_state=5)
    s['qa_stratum'] = s.qa_stratum
    save_csv(OUTD / 'PROD_HUMAN_REVIEW_BLIND.csv', s[[ID, TITLE, ABSTRACT, 'cpc_codes']].assign(human_label='', human_note=''))
    save_csv(OUTD / 'PROD_HUMAN_REVIEW_PRIVATE_KEY.csv', s[[ID, 'sample_stratum', 'qa_stratum', 'final_label', 'student_label', 'qwen_label', 'dani_selected', 'p_relevant', 'include_in_primary']])
    lab = d.final_label.replace('', 'PENDING_EVIDENCE')
    summ = dict(total=len(d), label_counts=lab.value_counts().to_dict(), primary_relevant=int(d.include_in_primary.astype(bool).sum()),
                primary_core=int((d.include_in_primary.astype(bool) & d.final_label.eq('CORE')).sum()),
                by_stratum={k: dict(n=int(len(g)), relevant=int(g.final_label.isin(['CORE', 'ENABLING']).sum()), primary=int(g.include_in_primary.astype(bool).sum())) for k, g in d.groupby('qa_stratum')}, decision_sources=d.decision_source.value_counts().to_dict(),
                needs_human_review=int(d.needs_human_review.astype(bool).sum()), qwen_role=qwen_role, qwen_reviewed=int(d.qwen_label.ne('').sum()),
                relevant_by_route={r: int(((d.final_label.isin(['CORE', 'ENABLING'])) & d.retrieval_routes.str.contains(r)).sum()) for r in
                                   ['original_V2', 'expanded_direct', 'expanded_broad_grid', 'expanded_title', 'expanded_abstract']},
                new_only_relevant=int((d.final_label.isin(['CORE', 'ENABLING']) & ~d.retrieval_routes.str.contains('original_V2')).sum()),
                dani_rule_selected=int(d.dani_selected.astype(bool).sum()),
                blind_sample=dict(simple_random=int((s.sample_stratum == 'simple_random').sum()), targeted=int((s.sample_stratum == 'targeted_risk').sum())),
                validation_status='AI-assisted provisional; not independently human-validated on PROD', utc=time.strftime('%Y-%m-%dT%H:%M:%S'))
    dump(OUTD / 'PROD_FINAL_STATUS.json', summ); print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'route': route()
    else: export(sys.argv[2] if len(sys.argv) > 2 else 'flag')
