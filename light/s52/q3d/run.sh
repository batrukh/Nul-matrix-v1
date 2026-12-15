#!/bin/bash
# використання: bash run.sh jobs.txt  (resume з ck; готові пропускає)
export NUMBA_CACHE_DIR=/tmp/nbc4
cd /tmp && xargs -P4 -L1 python3 /mnt/project-files/model/s52/q3d/mc564.py < $1 >> /mnt/project-files/model/s52/q3d/run.log 2>&1
echo "ALLDONE $1" >> /mnt/project-files/model/s52/q3d/run.log
