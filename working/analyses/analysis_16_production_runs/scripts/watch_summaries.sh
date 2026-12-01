#!/bin/bash
# Wait for the summaries of a list of runs of Analysis 16, and exit with one line that says why.
# A code-based watcher for a Claude session (Bash, run_in_background): it costs nothing while it waits.
#
#   bash scripts/watch_summaries.sh "<time limit, UTC, e.g. 2026-12-03 12:00>" <run> [<run> ...]
#
# <run> is a run name under runs/ (as in RUNLIST.yaml). It exits when
#   - every run has its summary.json                        -> "COMPLETE ..."
#   - a part of one of the runs records "outcome": "error"  -> "ERROR OUTCOME ..."   (a watcher that waits for all N never
#                                                                                      fires if one run fails)
#   - no agn-prod-l1 / agn-prod-l2 job is in the queue      -> "NO LANE JOB IN THE QUEUE ..."  (checked twice, 2 min apart)
#   - the time limit has passed                              -> "TIME LIMIT ..."
# It looks every 10 minutes. It reads only; it submits, holds and cancels nothing.
set -u
A="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIMIT=$(date -u -d "$1" +%s) || { echo "bad time limit: $1"; exit 2; }
shift
[ $# -ge 1 ] || { echo "no run given"; exit 2; }
now() { date -u +%FT%TZ; }
lanes() { squeue -h -u "$USER" -n agn-prod-l1,agn-prod-l2 -o %i 2>/dev/null; }
while :; do
  n=0
  for r in "$@"; do [ -s "$A/runs/$r/summary.json" ] && n=$((n + 1)); done
  if [ "$n" -eq $# ]; then echo "COMPLETE $(now): $n of $# summaries"; exit 0; fi
  bad=""
  for r in "$@"; do
    for f in "$A/runs/$r"/*/attempts.json; do
      [ -f "$f" ] && grep -q '"outcome": "error"' "$f" && bad="$bad ${f#$A/runs/}"
    done
  done
  if [ -n "$bad" ]; then echo "ERROR OUTCOME $(now): $n of $# summaries;$bad"; exit 1; fi
  if [ -z "$(lanes)" ]; then
    sleep 120
    if [ -z "$(lanes)" ]; then echo "NO LANE JOB IN THE QUEUE $(now): $n of $# summaries"; exit 1; fi
  fi
  if [ "$(date -u +%s)" -ge "$LIMIT" ]; then echo "TIME LIMIT $(now): $n of $# summaries"; exit 1; fi
  sleep 600
done
