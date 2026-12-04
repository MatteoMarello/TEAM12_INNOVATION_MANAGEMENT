"""Compare local Qwen reviewer vs fine-tuned student on the same cases (ref300 human-reviewed diagnostic + 200 teacher-calibration cases).
Decides the Qwen role (override vs flag) from evidence. Output: /content/qwen_eval/qwen_vs_student.json
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import *
import student, ft

SD = Path(os.environ.get('TEAM12_OUT', '/content/team12_student')); QD = Path(os.environ.get('TEAM12_QEVAL', '/content/qwen_eval'))


def main():
    P = json.loads((SD / 'model/team12_params.json').read_text()); t = P['relevance_thresholds']['0.95']
    q = read_csv(QD / 'qwen_results.csv'); inp = read_csv(HERE + '/qwen_eval_input.csv')
    teacher, ref, _ = load_teachers(); d, tr, sel, cal = student.split_teacher(teacher, ref)
    pc = ft.softmax(np.load(SD / 'cal_logits.npy'), P['temperature'])
    dec = lambda p: np.where(p[:, :2].sum(1) >= t, CLASSES[p[:, :2].argmax(1)], 'IRRELEVANT')
    cal_df = d.iloc[cal][[ID, LABEL]].assign(student=dec(pc), p_rel=pc[:, :2].sum(1))
    r = read_csv(SD / 'reference300_diagnostic_ft.csv'); pr = r[['p_core', 'p_enabling', 'p_irrelevant']].to_numpy()
    ref_df = r[[ID, LABEL]].assign(student=dec(pr), p_rel=pr[:, :2].sum(1))
    out = {}
    for name, g in [('ref300_human_reviewed', ref_df), ('teacher_cal200', cal_df)]:
        g = g.merge(inp[[ID]], on=ID).merge(q[[ID, 'valid', 'qwen_label']], on=ID, how='left')
        v = g.valid.fillna(0).astype(int).eq(1)
        if v.sum() < 10: out[name] = dict(n=len(g), qwen_valid=int(v.sum()), note='not evaluated (skipped to save GPU time)'); continue
        res = dict(n=len(g), qwen_valid=int(v.sum()), qwen_invalid=int((~v).sum()),
                   student_on_valid=metrics(g.loc[v, LABEL], g.loc[v, 'student']), qwen_on_valid=metrics(g.loc[v, LABEL], g.loc[v, 'qwen_label']))
        # performance on the uncertain region only (where routing would send cases)
        unc = v & (g.p_rel > 0.15) & (g.p_rel < 0.9)
        if unc.sum() >= 10:
            res['uncertain_region'] = dict(n=int(unc.sum()), student=metrics(g.loc[unc, LABEL], g.loc[unc, 'student']), qwen=metrics(g.loc[unc, LABEL], g.loc[unc, 'qwen_label']))
        agree = v & ((g.qwen_label != 'IRRELEVANT') == (g.student != 'IRRELEVANT'))
        res['binary_agreement_rate'] = float(agree.sum() / max(1, v.sum()))
        res['accuracy_when_agree_binary'] = float(((g.loc[agree, LABEL] != 'IRRELEVANT') == (g.loc[agree, 'student'] != 'IRRELEVANT')).mean()) if agree.any() else None
        out[name] = res
    thr = json.loads((QD / 'throughput.json').read_text()) if (QD / 'throughput.json').exists() else {}; out['throughput'] = thr
    s = lambda k, m: out['ref300_human_reviewed'][k][m]
    better = (s('qwen_on_valid', 'macro_f1') > s('student_on_valid', 'macro_f1')) and (s('qwen_on_valid', 'binary_f1') >= s('student_on_valid', 'binary_f1'))
    out['decision'] = dict(qwen_role='override' if better else 'flag',
                           rule='override only if Qwen beats the student on BOTH macro-F1 and binary F1 on the human-reviewed reference; otherwise Qwen is a second opinion and binary disagreements go to human review',
                           caveat='ref300 is a historical non-independent diagnostic; small n; teacher_cal200 uses AI teacher labels')
    dump(QD / 'qwen_vs_student.json', out)
    short = lambda m: {k: round(m[k], 3) for k in ('accuracy', 'macro_f1', 'binary_precision', 'binary_recall', 'binary_f1')}
    for k in ('ref300_human_reviewed', 'teacher_cal200'):
        if 'student_on_valid' not in out[k]: print(k, out[k]); continue
        print(k, 'valid', out[k]['qwen_valid'], '/', out[k]['n'], 'STUDENT', short(out[k]['student_on_valid']), 'QWEN', short(out[k]['qwen_on_valid']),
              'agree', round(out[k]['binary_agreement_rate'], 3), 'unc', {a: short(b) for a, b in out[k].get('uncertain_region', {}).items() if a != 'n'})
    print('throughput', thr); print('DECISION', out['decision']['qwen_role'])


if __name__ == '__main__': main()
