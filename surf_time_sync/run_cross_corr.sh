#!/bin/bash

source ~/.bashrc
for array in {0..21}
do
    python /home/darcynewmark/pueo_scripts/surf_time_sync/cross_corr.py --array=$array
done
