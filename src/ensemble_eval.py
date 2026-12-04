"""Does combining the final student with the logit teacher help? Weight w and decision threshold chosen on ref_dev; reported on ref_test.
Also reports the restricted 'uncertain band' variant (teacher only consulted when student p_rel is in the band)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import ft
from infer_gpu import FTStudent

mdir = Path(sys.argv[1]); ref = read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ref300_split.csv'))
S = FTStudent(mdir); ps = ft.softmax(S.logits(ref), S.p['temperature']); t = S.p['relevance_thresholds']['0.95']
T = read_csv('/content/teacher_bench/q4b_fs.csv').set_index(ID).loc[ref[ID]]
bias = json.load(open('/content/teacher_bench/summary.json'))['q4b_fs.csv']['bias']
z = T[['z_core', 'z_enabling', 'z_irrelevant']].to_numpy() + np.array(bias); pt = np.exp(z - z.max(1, keepdims=True)); pt /= pt.sum(1, keepdims=True)
dev = (ref.ref_split == 'ref_dev').to_numpy(); y = ref[LABEL].to_numpy()


def decide(p, thr): return np.where(p[:, :2].sum(1) >= thr, CLASSES[p[:, :2].argmax(1)], 'IRRELEVANT')
def sm(m): return {k: round(m[k], 3) for k in ('accuracy', 'macro_f1', 'binary_precision', 'binary_recall', 'binary_f1')}


res = {'student_only_dev': sm(metrics(y[dev], decide(ps[dev], t))), 'student_only_test': sm(metrics(y[~dev], decide(ps[~dev], t))),
       'teacher_only_test': sm(metrics(y[~dev], CLASSES[pt[~dev].argmax(1)]))}
best = None
for w in np.arange(0, 1.01, 0.1):
    pe = np.exp(w * np.log(ps + 1e-9) + (1 - w) * np.log(pt + 1e-9)); pe /= pe.sum(1, keepdims=True)
    for thr in np.arange(0.1, 0.61, 0.05):
        m = metrics(y[dev], decide(pe[dev], thr)); s = m['macro_f1'] + m['binary_f1'] + 0.5 * m['binary_recall']
        if best is None or s > best[0]: best = (s, w, thr)
_, w, thr = best
pe = np.exp(w * np.log(ps + 1e-9) + (1 - w) * np.log(pt + 1e-9)); pe /= pe.sum(1, keepdims=True)
res['ensemble'] = dict(w_student=round(float(w), 2), threshold=round(float(thr), 2), dev=sm(metrics(y[dev], decide(pe[dev], thr))), test=sm(metrics(y[~dev], decide(pe[~dev], thr))),
                       test_confusion=metrics(y[~dev], decide(pe[~dev], thr))['confusion'])
band = (ps[:, :2].sum(1) >= 0.13) & (ps[:, :2].sum(1) < 0.917)
pb = np.where(band[:, None], pe, ps); tb = np.where(band, thr, t)
db = np.where(pb[:, :2].sum(1) >= tb, CLASSES[pb[:, :2].argmax(1)], 'IRRELEVANT')
res['ensemble_band_only'] = dict(band_share=round(float(band.mean()), 3), dev=sm(metrics(y[dev], db[dev])), test=sm(metrics(y[~dev], db[~dev])))
dump('/content/al/ensemble_eval.json', res); print(json.dumps(res, indent=1))
