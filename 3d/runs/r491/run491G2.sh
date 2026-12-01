#!/bin/bash
# (491Г) лише ±0,03, ідемпотентно
cd /mnt/project-files/model/s52/r491
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for spec in "0.3 20 2.685" "0.3 24 2.705" "0.36 24 2.792" "0.3 40 2.735" "0.36 40 2.836"; do
 set -- $spec; h=$1; L=$2; p=$3
 for d in -0.03 0.03; do s=$(python3 -c "print(round($p+($d),3))"); f=$(python3 -c "print(f'eig_s{$s:g}_h{$h:g}_L$L'+'_n100.json')"); [ -f "$f" ] || echo "$s $h $L"; done
done | xargs -P4 -L1 bash -c 'python3 /mnt/project-files/model/s52/r453/eig453n.py $0 $1 $2 >> log491G.txt 2>&1'
touch G.done
