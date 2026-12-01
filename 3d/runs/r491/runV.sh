#!/bin/bash
cd /mnt/project-files/model/s52/r491
{ for dt in 0.01 0.005 0.0025 0.00125; do echo "$dt 1 2"; done
  for s in 1 2 3 4 5 6 7 8; do echo "0.005 $s 100"; echo "0.0025 $s 100"; done; } | xargs -P${P:-2} -L1 bash jobV.sh
touch V.done
