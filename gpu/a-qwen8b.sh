#!/usr/bin/env bash
# GPU job A (omega-gpu): experiment 2026-12-03-0700-llm-counts-calibrated-qwen8b = 1536's setup through local_yesno with
# Qwen/Qwen3-8B-Base (bf16, 16.4 GB) instead of Qwen3-1.7B-Base (parent 1549). Runs on AWS omega-gpu (g6.2xlarge, NVIDIA L4 24 GB).
# Three steps, each run by hand:
#   1. here (omega server):  bash gpu/a-qwen8b.sh pack     -> /mnt/depo1/omega/sim/gpu-jobs/<exp>/  (about 320 MB)
#      rsync that folder to the machine, e.g.  rsync -a /mnt/depo1/omega/sim/gpu-jobs/<exp>/ omega-gpu:job/
#   2. on the machine:       cd job && bash a-qwen8b.sh remote   (about 1 h: 10 min setup and download, 5 min smoke, 40-60 min run)
#      -> job/out.tar.gz (result.json, prompts.json or error.txt, predictions.parquet, run.log); rsync it back into the same folder
#   3. here:                 bash gpu/a-qwen8b.sh unpack   -> experiments/<exp>/ in the repo, DETAILS/<exp>/ on the HDD
# The run uses one git commit (a bundle, cloned on the machine), so result.json's commit describes exactly the code that ran.
# No API calls, no keys on the machine; cost = machine hours (run.py records gpu_seconds x the L4 rate).
set -euo pipefail
EXP=2026-12-03-0700-llm-counts-calibrated-qwen8b
PARENT=2026-12-02-1549-llm-counts-calibrated-qwen
MODEL=Qwen/Qwen3-8B-Base
SIM=/srv/omega/sim
DEPO=/mnt/depo1/omega/sim            # the same absolute path on the machine: run.py writes DETAILS there, HF weights go there
JOB=$DEPO/gpu-jobs/$EXP

case "${1:-}" in
pack)
  grep -q "\"$MODEL\"" $SIM/model/predictor/llm_calibrated/predict.py || { echo "llm_calibrated LOCAL lacks $MODEL"; exit 1; }
  git -C $SIM log -1 --format=%h -- experiments/$EXP/plan.json | grep -q . || { echo "commit plan.json first"; exit 1; }
  mkdir -p $JOB && cd $JOB
  git -C $SIM bundle create $JOB/sim.bundle HEAD dev && git -C $SIM rev-parse dev > commit.txt
  tar -C $SIM -cf ham.tar data/open-ecommerce/ham
  cp $DEPO/experiments/$PARENT/predictions.parquet parent-predictions.parquet
  cp $SIM/gpu/a-qwen8b.sh .
  echo "packed $(cat commit.txt) in $JOB:"; du -sh $JOB/* ;;

remote)
  cd "$(dirname "$0")"; HERE=$PWD
  nvidia-smi --query-gpu=name,memory.total --format=csv; df -h . | tail -1
  sudo mkdir -p $DEPO/experiments/$PARENT $DEPO/hf && sudo chown -R "$(id -un)" $DEPO
  cp parent-predictions.parquet $DEPO/experiments/$PARENT/predictions.parquet
  [ -d sim ] || { git clone -q sim.bundle sim && git -C sim checkout -q "$(cat commit.txt)" && tar -C sim -xf ham.tar; }
  if [ ! -x venv/bin/python ]; then   # uv brings its own Python 3.12, whatever the image has
    python3 -m venv uvenv && uvenv/bin/pip -q install uv
    uvenv/bin/uv venv -q -p 3.12 venv
    uvenv/bin/uv pip install -q -p venv/bin/python torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    uvenv/bin/uv pip install -q -p venv/bin/python transformers==5.25.0 tokenizers==0.23.3 safetensors==0.8.0 \
      huggingface-hub==2.5.0 pandas==3.1.2 numpy==2.5.5 pyarrow==26.0.1 lightgbm==4.7.0 scipy==1.18.1
  fi
  export HF_HOME=$DEPO/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  venv/bin/python -c "from huggingface_hub import snapshot_download as s; s('$MODEL', cache_dir='$DEPO/hf')"
  cd sim
  # Smoke: load the model and read the longest persona (most purchases) with all 20 questions: catches a bad
  # environment or an out-of-memory before the hour-long run.
  ../venv/bin/python - <<EOF 2>&1 | tee ../run.log
import importlib, time
from model.predictor.local_yesno.predict import HEAD, load_model, person_yes, question
d = importlib.import_module("data.open-ecommerce.load").load("2022-07-01"); d.pop("target"); d.pop("target_orders", None)
h = d["history"][d["history"]["date"] < d["cutoff"]]
top = h["person"].value_counts().index[0]
p = d["people"].set_index("person").loc[top].to_dict() | {"person": top}
text = importlib.import_module("model.persona.history_counts.persona").write(p, h[h["person"] == top], d)
model, tok, yesno = load_model("$MODEL")
qs = [tok.encode("\n\n" + question(c, d["cutoff"], d["period_days"])) for c in d["categories"]]
t = time.time(); ys = person_yes(model, tok, yesno, tok.encode(HEAD + text), qs)
import torch; print("smoke ok:", len(tok.encode(text)), "persona tokens,", round(time.time() - t, 2), "s,",
                   round(torch.cuda.max_memory_allocated() / 2**30, 1), "GiB peak, P(yes)", [round(y, 3) for y in ys[:5]])
EOF
  ( ../venv/bin/python run.py experiments/$EXP || true ) 2>&1 | tee -a ../run.log
  tar -czf $HERE/out.tar.gz -C $HERE run.log -C $HERE/sim experiments/$EXP -C $DEPO experiments/$EXP 2>/dev/null \
    || tar -czf $HERE/out.tar.gz -C $HERE run.log -C $HERE/sim experiments/$EXP
  echo "done: $HERE/out.tar.gz" ;;

unpack)
  cd $JOB && mkdir -p out && tar -xzf out.tar.gz -C out
  cp -n out/experiments/$EXP/*.json $SIM/experiments/$EXP/ 2>/dev/null || true
  [ -f out/experiments/$EXP/error.txt ] && { echo "run failed:"; tail -5 out/experiments/$EXP/error.txt; }
  [ -f out/experiments/$EXP/predictions.parquet ] && mkdir -p $DEPO/experiments/$EXP && cp -n out/experiments/$EXP/*.parquet $DEPO/experiments/$EXP/
  ls -la $SIM/experiments/$EXP $DEPO/experiments/$EXP 2>/dev/null; tail -3 out/run.log ;;

*) echo "usage: bash gpu/a-qwen8b.sh pack | remote | unpack"; exit 2 ;;
esac
