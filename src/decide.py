"""Adopt the active-learning round model by a pre-registered rule (ref_test is never used to decide).
Candidate if, vs round 0: teacher-cal binary F1 >= -0.01, ref_dev macro-F1 >= -0.02, ref_dev binary recall >= -0.02.
Among candidates (incl. round 0) pick the highest PRODEVAL weighted agreement with the teacher; ties -> later round."""
import json, glob, sys
R = {int(f.split('round')[1].split('_')[0]): json.load(open(f)) for f in glob.glob('/content/al/round*_eval.json') if 'round99' not in f}
b = R[0]; cands = []
for r, e in sorted(R.items()):
    ok = (e['teacher_cal_AI']['binary_f1'] >= b['teacher_cal_AI']['binary_f1'] - 0.01 and e['ref_dev_human']['macro_f1'] >= b['ref_dev_human']['macro_f1'] - 0.02
          and e['ref_dev_human']['binary_recall'] >= b['ref_dev_human']['binary_recall'] - 0.02)
    if ok: cands.append((e['prodeval_vs_teacher']['weighted_binary_agreement'], r))
best = max(cands)[1]
mdir = '/content/team12_student_v2/model' if best == 0 else f'/content/al/round{best}/model'
json.dump({'adopted_round': best, 'model_dir': mdir, 'candidates': cands, 'rule': __doc__}, open('/content/al/decision.json', 'w'), indent=1)
print(mdir)
