#!/usr/bin/env bash
# GPU jobs for AWS omega-gpu (g6.2xlarge, NVIDIA L4 24 GB): run committed experiments with run.py on the machine, in order.
#   1. here (omega server):  bash gpu/job.sh pack <job> <experiment>...   -> /mnt/depo1/omega/sim/gpu-jobs/<job>/
#      then:                 rsync -a /mnt/depo1/omega/sim/gpu-jobs/<job>/ omega-gpu:<job>/
#   2. on the machine:       bash <job>/job.sh remote      (setup about 10 min; then per experiment: weights, smoke test, run.py)
#      then here:            rsync -a omega-gpu:<job>/out.tar.gz /mnt/depo1/omega/sim/gpu-jobs/<job>/   and close the machine
#   3. here:                 bash gpu/job.sh unpack <job>  -> experiments/<name>/ (result.json, prompts.json or error.txt) in the repo,
#                            predictions and LoRA adapters under /mnt/depo1/omega/sim/ (experiments/<name>/, lora/)
# The machine runs one git commit (a bundle), so each result.json's commit is exactly the code that ran. No API calls, no keys.
set -euo pipefail
SIM=/srv/omega/sim
DEPO=/mnt/depo1/omega/sim   # the same absolute path on the machine: run.py writes DETAILS there; weights, venv and adapters too
plan() { python3 -c "import json,sys; p=json.load(open('$1/plan.json')); print(p$2)"; }

case "${1:-}" in
pack)
  JOB=$DEPO/gpu-jobs/$2; shift 2; mkdir -p $JOB/parents && cd $JOB
  for e in "$@"; do
    git -C $SIM log -1 --format=%h -- experiments/$e/plan.json | grep -q . || { echo "commit $e/plan.json first"; exit 1; }
    parent=$(plan $SIM/experiments/$e "['parent']")
    [ -f $DEPO/experiments/$parent/predictions.parquet ] && cp $DEPO/experiments/$parent/predictions.parquet parents/$parent.parquet
  done
  printf '%s\n' "$@" > experiments.txt
  rm -f sim.bundle && git -C $SIM bundle create $JOB/sim.bundle HEAD dev && git -C $SIM rev-parse dev > commit.txt
  tar -C $SIM -cf ham.tar data/open-ecommerce/ham && cp $SIM/gpu/job.sh .
  echo "packed $(cat commit.txt) in $JOB: $(tr '\n' ' ' < experiments.txt)"; du -sh $JOB ;;

remote)
  cd "$(dirname "$0")"; HERE=$PWD
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h / . | tail -2
  sudo mkdir -p $DEPO/experiments $DEPO/hf $DEPO/lora && sudo chown -R "$(id -un)" $DEPO
  for f in parents/*.parquet; do [ -e "$f" ] || continue; p=$(basename $f .parquet); mkdir -p $DEPO/experiments/$p; cp -n $f $DEPO/experiments/$p/predictions.parquet; done
  [ -d sim ] || { git clone -q sim.bundle sim && git -C sim checkout -q "$(cat commit.txt)" && tar -C sim -xf ham.tar; }
  V=$DEPO/gpu-venv
  if [ ! -x $V/bin/python ]; then   # uv brings its own Python 3.12, whatever the image has; versions as in the server's .venv-gpu
    python3 -m venv $DEPO/uv && $DEPO/uv/bin/pip -q install uv
    $DEPO/uv/bin/uv venv -q -p 3.12 $V
    $DEPO/uv/bin/uv pip install -q -p $V/bin/python torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    $DEPO/uv/bin/uv pip install -q -p $V/bin/python transformers==5.25.0 tokenizers==0.23.3 safetensors==0.8.0 \
      huggingface-hub==2.5.0 pandas==3.1.2 numpy==2.5.5 pyarrow==26.0.1 lightgbm==4.7.0 scipy==1.18.1
  fi
  export HF_HOME=$DEPO/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  cd sim
  for e in $(cat ../experiments.txt); do
    echo "=== $e $(date -Is)" | tee -a ../run.log
    parent=$(plan experiments/$e "['parent']"); model=$(plan experiments/$e "['setup']['model']")
    [ -f $DEPO/experiments/$parent/predictions.parquet ] || { echo "no predictions of parent $parent: stop" | tee -a ../run.log; break; }
    $V/bin/python -c "from huggingface_hub import snapshot_download as s; s('$model', cache_dir='$DEPO/hf')" >> ../run.log 2>&1 || { echo "download of $model failed: stop" | tee -a ../run.log; break; }
    $V/bin/python -m gpu.smoke experiments/$e 2>&1 | grep -v Warning | tee -a ../run.log | grep -q "smoke ok" || { echo "smoke failed: stop" | tee -a ../run.log; break; }
    ( $V/bin/python run.py experiments/$e || true ) 2>&1 | grep --line-buffered -v Warning | tee -a ../run.log || true
    [ -f experiments/$e/result.json ] || { echo "$e failed: stop" | tee -a ../run.log; break; }
  done
  cd $HERE && mkdir -p out/repo out/depo && cp run.log out/
  for e in $(cat experiments.txt); do
    [ -d sim/experiments/$e ] && cp -r sim/experiments/$e out/repo/
    [ -d $DEPO/experiments/$e ] && cp -r $DEPO/experiments/$e out/depo/
  done
  cp -r $DEPO/lora out/depo/ && tar -czf out.tar.gz out && echo "done: $HERE/out.tar.gz"; tail -5 run.log ;;

unpack)
  JOB=$DEPO/gpu-jobs/$2; cd $JOB && rm -rf out && tar -xzf out.tar.gz
  for d in out/repo/*/; do e=$(basename $d); cp -n $d/*.json $d/*.txt $SIM/experiments/$e/ 2>/dev/null || true; done
  for d in out/depo/*/; do e=$(basename $d); mkdir -p $DEPO/$( [ $e = lora ] && echo lora || echo experiments/$e ); done
  for d in out/depo/*/; do e=$(basename $d); [ $e = lora ] && cp -n $d/* $DEPO/lora/ || cp -n $d/* $DEPO/experiments/$e/; done
  grep -E "^===|verdict|brier|smoke|stop|Error" out/run.log | tail -20 ;;

*) echo "usage: bash gpu/job.sh pack <job> <experiment>... | remote | unpack <job>"; exit 2 ;;
esac
