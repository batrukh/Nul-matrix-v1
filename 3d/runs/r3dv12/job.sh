#!/bin/bash
# bash job.sh ARM SEED ; ARM: A1 A2 A3 A4 B0 B1 B2 B3 ; done-файл => пропуск (resume черги)
R=/mnt/project-files/model/s52; D=$R/r3dv12; arm=$1; s=$2; d=$D/runs/${arm}_s$s; mkdir -p $d; cd $d; [ -f done ] && exit 0
ac=0.1; unset RHOMIN AOFF; export DELTA=1e-6
case $arm in A1) export RHOMIN=0.02;; A2) export RHOMIN=0.10;; A3) export DELTA=1e-4;; A4) export DELTA=1e-8;; B0) ac=0;; B1) export AOFF=5;; B2) export AOFF=10;; B3) export AOFF=15;; esac
rm -f log; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 timeout 1500 python3 -B $D/rq_v12.py sgn=0 L=16 s0=3.0 h=0.3 seed=$s Tt=100 ell=4 ck=1000 ac=$ac dt=0.005 >> log 2>&1 && touch done
