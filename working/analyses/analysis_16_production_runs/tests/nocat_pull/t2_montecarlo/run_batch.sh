#!/bin/bash
# run_samples.py over a list of realizations, sequentially (one 6-CPU process)
cd /hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs/tests/nocat_pull/t2_montecarlo
NS=$1; shift
for R in "$@"; do
  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 /hildafs/projects/phy230014p/magana/envs/darksirens-core-e7c3007/bin/python run_samples.py $R $NS 2>&1 | grep -v -i warning
done
