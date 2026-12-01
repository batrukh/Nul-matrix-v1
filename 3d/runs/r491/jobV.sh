#!/bin/bash
# (491В) bash jobV.sh DT SEED TT ; окрема тека на прогін, перезапуск продовжує з ck
R=/mnt/project-files/model/s52; d=$R/r491/V/dt$1_s$2_T$3; mkdir -p $d; cd $d; [ -f done ] && exit 0
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python3 -B $R/r396/rq383g.py sgn=0 L=16 s0=3.0 h=0.3 seed=$2 Tt=$3 ell=4 ck=5 ac=0.1 dt=$1 >> log 2>&1 && touch done
