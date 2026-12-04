#!/bin/bash
# Team 12 — full resumable run on Kaggle (2x T4). Markers in /content/state. Prints "STAGE ..." lines only.
set -u
K=/kaggle/working; mkdir -p $K/c; [ -e /content ] || ln -s $K/c /content
S=/content/state; mkdir -p $S; IN=/kaggle/working/in
export TEAM12_SPLIT_FILE=/content/team12_student/teacher_splits_ft.csv CUDA_VISIBLE_DEVICES=0 AL_TEACHER_GPU=1 AL_N=400 TOKENIZERS_PARALLELISM=false
export AL_TEACHER='{"model":"Qwen/Qwen3-4B-Instruct-2507","quant":null,"fewshot":1,"bias":[-4.0,0.5,0.0],"tau":0.9}'
P=/content/TEAM12_LOCAL_PIPELINE
st(){ echo "STAGE $1 $(date -u +%H:%M:%S)"; }
if [ ! -f $S/s0 ]; then
  cd /content && unzip -oq $IN/TEAM12_LOCAL_PIPELINE.zip && cp -f $IN/*.py $IN/*.csv $P/ && cp -f $IN/student.py $P/student.py
  cat $IN/p_0* > PROD_TEXTS_PRIVATE.csv.xz && echo "a7cd64d04e13c73a33dc44ccae45f206569f7c84bbbdb5d5e23c3c84b7f512d5  PROD_TEXTS_PRIVATE.csv.xz" | sha256sum -c - || exit 1
  mkdir -p team12_work && xz -dc PROD_TEXTS_PRIVATE.csv.xz > team12_work/prod_texts.csv
  cd /content && unzip -oq $IN/small_clean.zip && cp -r s/bk/team12_student /content/team12_student && cp -r s/qwen_sample /content/qwen_sample && cp -r s/qwen_eval /content/qwen_eval && cp s/TEAM12_LOCAL_PIPELINE/qwen_extra_train.csv $P/
  pip -q install transformers==5.23.0 sentence-transformers==5.1.2 > /content/pip.log 2>&1
  python -c "import transformers,torch,sklearn;print(transformers.__version__,torch.__version__,sklearn.__version__,torch.cuda.device_count())"
  touch $S/s0; st setup_done
fi
cd $P
if [ ! -f $S/s1 ]; then
  TEAM12_OUT=/content/team12_student_v2 python ft.py --stage final --model patentsberta_ft_cpc --extra qwen_extra_train.csv > /content/final_v2.log 2>&1 || { st v2_FAILED; tail -5 /content/final_v2.log; exit 1; }
  grep -o '"reference300_diagnostic".*' /content/team12_student_v2/final_training_report.json | head -c 300; echo
  touch $S/s1; st v2_trained
fi
if [ ! -f $S/s2 ]; then
  TEAM12_WORK=/content/team12_work python infer_gpu.py /content/team12_work/prod_texts.csv /content/team12_student_v2/model > /content/infer_v2.log 2>&1 || { st infer_FAILED; tail -5 /content/infer_v2.log; exit 1; }
  touch $S/s2; st infer_v2_done
fi
[ -f /content/al/sets.csv ] || python al.py init > /content/al_init.log 2>&1
for R in 1 2 3; do
  if [ ! -f $S/r$R ]; then
    python al.py round $R > /content/al_round$R.log 2>&1 || { st round${R}_FAILED; grep -E "Error|error" /content/al_round$R.log | tail -3; break; }
    touch $S/r$R; st round${R}_done; python /content/TEAM12_LOCAL_PIPELINE/al_summary.py 2>/dev/null | grep -A3 "ROUND $R" | cut -c1-260
  fi
done
M=$(python decide.py); st "adopted $M"
W=/content/team12_work
if [ "$M" != "/content/team12_student_v2/model" ]; then
  W=/content/team12_work_final; mkdir -p $W/infer; ln -sf /content/team12_work/prod_texts.csv $W/prod_texts.csv
  for d in tfidf_proba sbert_dani_text; do [ -e $W/infer/$d ] || ln -s /content/team12_work/infer/$d $W/infer/$d; done
  if [ ! -f $S/s5 ]; then TEAM12_WORK=$W python infer_gpu.py $W/prod_texts.csv $M > /content/infer_final.log 2>&1 && touch $S/s5; st final_infer_done; fi
fi
TEAM12_WORK=$W TEAM12_MODEL=$M python assemble.py route > /content/route_final.log 2>&1; st route_done
TEAM12_WORK=$W TEAM12_MODEL=$M TEAM12_QWEN=/content/qwen_sample python assemble.py export flag > /content/export_final.log 2>&1; st export_done
cd /content && rm -f $K/OUT_*.zip
zip -qj $K/OUT_REPORTS.zip /content/al/*.json /content/al/round*_accepted.csv /content/al/sets.csv $W/routing_report.json $W/final/PROD_FINAL_STATUS.json /content/*.log /content/team12_student_v2/final_training_report.json /content/team12_student_v2/ft_log.jsonl
(cd $W/final && zip -q $K/OUT_CLASSIFICATION_PRIVATE.zip *)
python - <<'P'
import os,json,shutil
from safetensors.torch import load_file, save_file
m=json.load(open('/content/al/decision.json'))['model_dir']; o='/content/adopted_model'; shutil.rmtree(o,ignore_errors=True); shutil.copytree(m,o)
sd=load_file(o+'/model.safetensors'); save_file({k:(v.half() if v.is_floating_point() else v) for k,v in sd.items()},o+'/model.safetensors',metadata={'format':'pt'})
P
(cd /content && zip -qr $K/OUT_MODEL_ADOPTED_fp16.zip adopted_model)
ls -la $K/OUT_*.zip; st ALL_DONE
cat $W/final/PROD_FINAL_STATUS.json | head -c 1500
