#!/bin/bash
cd /mnt/project-files/model/s52/r3dv12
for a in A1 A2 A3 A4 B0 B1 B2 B3; do for s in 1 2 3 4 5 6 7 8; do echo "$a $s"; done; done | xargs -P4 -L1 bash job.sh
n=$(ls runs/*/done | wc -l); echo "done $n/64 $(date -u)" >> progress.txt; [ $n -eq 64 ] && touch ALL.done
