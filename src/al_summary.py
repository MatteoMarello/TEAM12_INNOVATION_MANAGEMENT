import json,glob
for f in sorted(glob.glob('/content/al/round*_eval.json'), key=lambda x:int(x.split('round')[1].split('_')[0])):
    r=json.load(open(f));p=r['prodeval_vs_teacher']
    print('ROUND',r['round'],'probe',{k:v for k,v in r['probe'].items() if k!='n'})
    print('  prodeval agreement',p['weighted_binary_agreement'],{k[:6]:(v['student_rel'],v['teacher_rel']) for k,v in p['by_stratum'].items()})
    print('  ref_test',{k:r['ref_test_human'][k] for k in ('accuracy','macro_f1','binary_precision','binary_recall','binary_f1')})
    print('  teacher_cal',{k:r['teacher_cal_AI'][k] for k in ('accuracy','macro_f1','binary_precision','binary_recall','binary_f1')})
import os
for R in (1,2,3):
    f=f'/content/al/round{R}_accepted.csv'
    if os.path.exists(f):
        import pandas as pd;a=pd.read_csv(f);print('accepted',R,len(a),a.final_policy_label.value_counts().to_dict(),a.stratum.value_counts().to_dict())
