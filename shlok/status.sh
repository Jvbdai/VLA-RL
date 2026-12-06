#!/usr/bin/env bash
# Running evaluations (by output dir), GPU memory, load.
for pid in $(pgrep -f 'scripts/eval_study.py'); do
  tr '\0' ' ' < /proc/$pid/cmdline | grep -o -- '--output [^ ]*' | sed "s|.*/runs/|  running: |"
done
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; uptime
