"""Evaluate logit-teacher configurations on the human-reviewed reference split.
Bias (2 free logit offsets) and confidence threshold tau are fitted on ref_dev ONLY; ref_test is reported untouched."""
import sys, os, json, glob, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

ref = read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ref300_split.csv'))


def probs(r, b):
    z = r[['z_core', 'z_enabling', 'z_irrelevant']].to_numpy() + np.array(b); p = np.exp(z - z.max(1, keepdims=True)); return p / p.sum(1, keepdims=True)


def short(m): return {k: round(m[k], 3) for k in ('accuracy', 'macro_f1', 'binary_precision', 'binary_recall', 'binary_f1')}


out = {}
for f in sorted(glob.glob('/content/teacher_bench/*.csv')):
    r = read_csv(f).merge(ref[[ID, LABEL, 'ref_split']], on=ID); dev = r[r.ref_split == 'ref_dev']; te = r[r.ref_split == 'ref_test']
    meta = json.load(open(f + '.meta.json'))
    grid = np.arange(-4, 4.01, 0.25); best = (-1, (0, 0, 0))
    for bc, be in itertools.product(grid, grid):
        b = (bc, be, 0.0); m = metrics(dev[LABEL], CLASSES[probs(dev, b).argmax(1)]); s = m['macro_f1'] + 0.5 * m['binary_f1']
        if s > best[0]: best = (s, b)
    b = best[1]; pd_ = probs(dev, b); pt = probs(te, b)
    # tau: smallest confidence threshold giving >= 0.85 accuracy on ref_dev among accepted
    conf = pd_.max(1); corr = CLASSES[pd_.argmax(1)] == dev[LABEL].to_numpy(); tau = 1.0
    for t in np.sort(np.unique(conf)):
        k = conf >= t
        if k.sum() >= 20 and corr[k].mean() >= 0.85: tau = float(t); break
    kt = pt.max(1) >= tau
    out[os.path.basename(f)] = dict(sec_per_case=meta['sec_per_case'], vram=meta['vram_peak_GB'], prefix=meta['prefix_tokens'],
        raw_dev=short(metrics(dev[LABEL], CLASSES[probs(dev, (0, 0, 0)).argmax(1)])), raw_test=short(metrics(te[LABEL], CLASSES[probs(te, (0, 0, 0)).argmax(1)])),
        bias=[float(x) for x in b], cal_dev=short(metrics(dev[LABEL], CLASSES[pd_.argmax(1)])), cal_test=short(metrics(te[LABEL], CLASSES[pt.argmax(1)])),
        cal_test_confusion=metrics(te[LABEL], CLASSES[pt.argmax(1)])['confusion'],
        tau=tau, dev_coverage=round(float((conf >= tau).mean()), 3), test_coverage=round(float(kt.mean()), 3),
        test_acc_accepted=round(float((CLASSES[pt.argmax(1)][kt] == te[LABEL].to_numpy()[kt]).mean()), 3) if kt.any() else None)
dump('/content/teacher_bench/summary.json', out)
for k, v in out.items(): print(k, json.dumps(v))
