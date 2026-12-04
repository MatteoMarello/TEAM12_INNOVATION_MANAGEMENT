"""Domain-shift check and adaptation with local-Qwen labels on a stratified PROD sample.

python domain_adapt.py split    -> qwen_extra_train.csv (augment_train half) + qwen_heldout.csv (heldout_eval half), valid Qwen outputs only
python domain_adapt.py compare  -> old vs adapted student on (a) held-out Qwen-labelled PROD sample (stratum-weighted),
                                   (b) ref300 human-reviewed diagnostic, (c) teacher calibration split. Writes domain_adapt_report.json
Labels from Qwen are AI labels; the held-out half is never used for training or threshold calibration.
"""
import os, sys, json, sqlite3
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import *
import student, ft

QS = Path(os.environ.get('TEAM12_QSAMPLE', '/content/qwen_sample')); SAMPLE = Path(HERE) / 'qwen_prod_sample.csv'
OLD = Path('/content/team12_student'); NEW = Path('/content/team12_student_v2')


def split():
    s = read_csv(SAMPLE)
    con = sqlite3.connect(QS / 'qwen_checkpoint.sqlite'); rows = con.execute('SELECT id,valid,payload FROM reviews').fetchall(); con.close()
    q = pd.DataFrame([(i, v, json.loads(p)['label'] if v else '') for i, v, p in rows], columns=[ID, 'valid', LABEL])
    s = s.merge(q, on=ID, how='left'); s['valid'] = s.valid.fillna(0).astype(int)
    print('reviewed', s[LABEL].fillna('').ne('').sum(), 'valid', int(s.valid.sum()), 'of', len(s))
    print(pd.crosstab(s.stratum, s[LABEL].fillna('NA')))
    ok = s.valid.eq(1)
    save_csv(Path(HERE) / 'qwen_extra_train.csv', s[ok & s.qa_role.eq('augment_train')])
    save_csv(Path(HERE) / 'qwen_heldout.csv', s[ok & s.qa_role.eq('heldout_eval')])
    save_csv(Path(HERE) / 'qwen_sample_labels.csv', s)


def model_probs(mdir, d):
    from infer_gpu import FTStudent
    S = FTStudent(mdir); p = ft.softmax(S.logits(d), S.p['temperature']); return p, S.p


def weighted_bin(y, pred, w):
    y = np.asarray(y) != 'IRRELEVANT'; pr = np.asarray(pred) != 'IRRELEVANT'; w = np.asarray(w, float)
    tp = (w * (y & pr)).sum(); fp = (w * (~y & pr)).sum(); fn = (w * (y & ~pr)).sum()
    P = tp / max(1e-9, tp + fp); R = tp / max(1e-9, tp + fn)
    return dict(precision=round(P, 3), recall=round(R, 3), f1=round(2 * P * R / max(1e-9, P + R), 3), est_relevant_share=round(((w * y).sum() / w.sum()), 3))


def compare():
    h = read_csv(Path(HERE) / 'qwen_heldout.csv').fillna(''); teacher, ref, _ = load_teachers(); ref = ft.attach_cpc(ref)
    spl = read_csv(OLD / 'teacher_splits_ft.csv'); calids = spl[spl.split == 'calibration'][ID]
    cal = teacher[teacher[ID].isin(calids)].copy()
    w = h.stratum_N / h.groupby('stratum')[ID].transform('count')  # inverse inclusion probability
    rep = {}
    for tag, mdir in (('old_student', OLD / 'model'), ('adapted_student', NEW / 'model')):
        if not mdir.exists(): continue
        r = {}
        for name, d, y in (('heldout_qwen_prod', h, h[LABEL]), ('ref300_human', ref, ref[LABEL]), ('teacher_cal', cal, cal[LABEL])):
            p, P = model_probs(mdir, d); t = P['relevance_thresholds']['0.95']
            pred = np.where(p[:, :2].sum(1) >= t, CLASSES[p[:, :2].argmax(1)], 'IRRELEVANT')
            m = metrics(y, pred); r[name] = {k: round(m[k], 3) for k in ('accuracy', 'macro_f1', 'binary_precision', 'binary_recall', 'binary_f1')} | {'confusion': m['confusion'], 'n': len(d)}
            if name == 'heldout_qwen_prod':
                r[name]['stratum_weighted_vs_qwen'] = weighted_bin(y, pred, w)
                r[name]['by_stratum'] = {s: dict(n=int(g.sum()), student_rel=round(float((pred[g.to_numpy()] != 'IRRELEVANT').mean()), 3), qwen_rel=round(float((y[g] != 'IRRELEVANT').mean()), 3),
                                                 agree=round(float(((pred[g.to_numpy()] != 'IRRELEVANT') == (y[g] != 'IRRELEVANT')).mean()), 3)) for s, g in ((s, h.stratum == s) for s in sorted(h.stratum.unique()))}
        rep[tag] = r
    rep['note'] = 'heldout labels are local-Qwen AI labels (validated only on ref300); stratum weights = N_stratum / n_sampled'
    dump(Path(HERE) / 'domain_adapt_report.json', rep); print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    {'split': split, 'compare': compare}[sys.argv[1]]()
