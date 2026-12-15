# Light from threads — code and analysis scripts

Code record for the preprint "Light from threads: an emergent compact U(1) gauge theory on a tetrahedral network, and what it does not give" (V. Batrukh, 2026), [doi:10.5281/zenodo.25239595](https://doi.org/10.5281/zenodo.25239595)). This code: [doi:10.5281/zenodo.25238758](https://doi.org/10.5281/zenodo.25238758). The classical thread model itself is in the code record of the 3D paper (doi:10.5281/zenodo.24865259).

Python 3.11+, numpy, scipy, numba (Monte Carlo), sympy (exact expansion), matplotlib (figures). Scripts use absolute paths under `/mnt/project-files/model/s52`; either place `s52/` there (e.g. `ln -s "$PWD/s52" /mnt/project-files/model/s52`) or replace that prefix with `sed`.

| Paper | Script(s) | What it does |
|---|---|---|
| Sec. III, App. A | `s52/q2/qcheck497.py`, `s52/derive_qthreads.txt` | Hamiltonian part, Gauss law, constants f'', K, g² |
| Sec. III, Prop. 4 | `s52/derive560.txt` | background fractional charges (derivation) |
| Sec. IV, Table I | `s52/q2/ed498.py`, `run498.py`, `ana498.py` | exact diagonalization, 2×2 triangular torus |
| Sec. V, Fig. 2 | `s52/q3/mc499.py`, `mc499x.py`, `ana499*.py`; jobs `jobs499*.txt` | Wilson MC on Kuhn × time (isotropic, anisotropic ξ) |
| Sec. V, two loop classes; finite-size scaling | `s52/q3d/mc564.py` (mode `P`), `ana564a.py`, `ana565.py`; jobs `jobs564a.txt`, `jobsall.txt`; result `result564_565.txt` | weighted Kuhn MC (β_A = 2β/(1+r), β_B = r·β_A); β_c for r = 1, 1.25, 1.5; β_c(L) and plaquette jump on L = 6–12 |
| Sec. VI, Tables II–III, Fig. 3 | `s52/q3/mc499p.py`; `s52/r507/e1_507.py`, `free507.py`; `s52/q3c/ana558.py`, `fit558.py`, `ana563.py`; jobs `jobs558.txt`, `jobs563.txt` | photon correlators, pooled GEVP + jackknife, free photon, c(β) on L=12 and 16 |
| Sec. VI, two loop classes | `s52/q3d/mc564.py` (mode `ph`), `free564.py`, `ana564b.py` | photon at r = 1.5 on L = 12 against the free weighted photon |
| Sec. VII, Table | `s52/q3e/mc500.py`, `ana500.py`, `fin500.py`, `ref500.py` | Creutz ratios, renormalized charge; `ref500.py` holds the lattice (cells) used everywhere |
| Sec. VIII, Props. 5–7, Fig. 4 | `s52/r506/disp506.py`, `aniso506.py`, `biref506.py`; `s52/r562/exact562.py`, `symb562.py`; `paper/kgrid.py`, `paper/fig4.py` | free spectrum, hidden O_h check, exact O(q⁴) dispersion (symbolic direction, ≈8 min) |
| Sec. IX, Fig. 5 | `s52/q5/mono510.py`, `ana510.py`, `wound510b.py`, `ana510b.py`, `derive510.py` | monopole currents, Dirac quantization, wound ball |
| Sec. VIII, two loop amplitudes | `s52/r564/twoK564.py` | free-theory κ(r) ∝ (3r−1)/(r+1) (Richardson extrapolation) |
| Sec. IX, Numerical result "worlds and wounds" | `s52/c513/v517.py` (snapshots, included in `s52/c513/runs/`), `s52/q3d/w566/prep566.py`, `mc566.py`, `ana566.py`; jobs `jobs566.txt`; result `result566.txt` | local coupling β_q = √(K_q/U_q)/ħ from the model's own t = 20 states; MC on 24³×6, 8 states |
| Figures | `paper/make_figs.py`, `paper/fig4.py` | Figs. 1–5 from the result files |
| App. D | `paper/litsearch.py`, `paper/claims*.tsv`, `paper/protocol.md` | literature search protocol |

Criteria written before each run: `s52/criterion*.txt`. Monte Carlo jobs: `xargs -P4 -L1 python3 s52/q3/mc499p.py < jobs563.txt` (arguments: L Lt β seed start n_therm n_meas outdir); checkpoints every 250 sweeps, automatic resume. Weighted runs: `bash s52/q3d/run.sh $PWD/s52/q3d/jobsall.txt` (arguments: mode L Lt β r seed start n_therm n_meas outdir; checkpoints every 100 sweeps; give the jobs file as an absolute path).

The snapshots in `s52/c513/runs/` were produced by `ELL=16 python3 s52/c513/v517.py 3.4 <seed> 0 20 24 0.15 x 0 30 0.01` (seeds 1–8). `v517.py` and `prep566.py` import the thread-model modules `r351/rq351f.py`, `r396/fastpatch.py` and `r447/` from the 3D code record (doi:10.5281/zenodo.24865259; in this repository `3d/runs/r351`, `3d/runs/r396`, `3d/runs/r447`); put them under `s52/`. The large per-loop maps `map_s*.npz` are not included; `prep566.py 1 2 3 4 5 6 7 8` rebuilds them in a few minutes.
