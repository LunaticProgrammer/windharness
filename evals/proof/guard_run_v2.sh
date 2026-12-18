#!/bin/bash
# Gate v2 rerun of setup C only, into results_v2/ (original results/ untouched).
# Low-disk guard: stops the run if free space < 3GB, waits for >= 6GB, then resumes (results are resumable).
cd ~/windharness && . .venv/bin/activate
LOG=evals/proof/run_v2.log
MODELS=llama3.2:3b,qwen2.5-coder:7b,llama3.1:8b,mistral:7b
free_gb() { df -g /System/Volumes/Data | tail -1 | awk '{print $4}'; }
while true; do
  while [ "$(free_gb)" -lt 6 ]; do echo "[guard] $(date) waiting for space: $(free_gb)GB free" >> $LOG; sleep 120; done
  echo "[guard] $(date) starting v2 run, $(free_gb)GB free" >> $LOG
  python evals/proof/run_proof.py --models $MODELS --runs 3 --setups C_windharness --out-dir evals/proof/results_v2 >> $LOG 2>&1 &
  PID=$!
  while kill -0 $PID 2>/dev/null; do
    if [ "$(free_gb)" -lt 3 ]; then echo "[guard] $(date) low disk $(free_gb)GB, stopping run to free swap" >> $LOG; kill $PID; sleep 30; kill -9 $PID 2>/dev/null; fi
    sleep 30
  done
  wait $PID; RC=$?
  if tail -5 $LOG | grep -q "ALL DONE"; then
    echo "[guard] $(date) finished" >> $LOG
    python evals/proof/compare_v2.py > /dev/null 2>> $LOG
    exit 0
  fi
  echo "[guard] $(date) run exited rc=$RC, restarting after pause" >> $LOG
  sleep 60
done
