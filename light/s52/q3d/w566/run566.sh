#!/bin/bash
export NUMBA_CACHE_DIR=/tmp/nbc4
cd /tmp && xargs -P4 -L1 python3 /mnt/project-files/model/s52/q3d/w566/mc566.py < /mnt/project-files/model/s52/q3d/w566/jobs566.txt >> /mnt/project-files/model/s52/q3d/w566/run566.log 2>&1
echo ALLDONE >> /mnt/project-files/model/s52/q3d/w566/run566.log
