# Null Matrix (Nul-matrix-v1), model v1

Code and data for the paper on model v1: a triangular network of complex links with a conserved intensity budget that boils by itself,
nucleates domains ("worlds"), keeps them apart by an elastic response of the substrate, and hosts a confined massless gauge mode and
Z₂ vortices. The paper also reports negative results (no long-range gravity, no domains in 3D), and their code is included.

**Paper:** V. Batrukh, *Self-boiling lattice of complex links: finite domains, elastic coexistence and a massless gauge mode in a 2D toy model of cosmogenesis*, preprint (2026), v1.4 [doi:10.5281/zenodo.24316806](https://doi.org/10.5281/zenodo.24316806) (v1.3: [doi:10.5281/zenodo.24112576](https://doi.org/10.5281/zenodo.24112576); v1.2: [doi:10.5281/zenodo.24049825](https://doi.org/10.5281/zenodo.24049825); v1.1: [doi:10.5281/zenodo.23890583](https://doi.org/10.5281/zenodo.23890583)) (all versions: [doi:10.5281/zenodo.23838333](https://doi.org/10.5281/zenodo.23838333)).
**2D code in this repository (v1.4, last 2D version, adds the runs of the v1.4 paper in `src/v14`, `data/v14` and Fig. 9; [doi:10.5281/zenodo.24316502](https://doi.org/10.5281/zenodo.24316502)). Previous code (v1.3, adds the director runs of Secs. 4.8–4.9 and the scripts behind Secs. 4.7–4.10 in `src/director`, `src/ext`; v1.2 added the variant of Sec. 4.7):** [doi:10.5281/zenodo.24112325](https://doi.org/10.5281/zenodo.24112325) (v1.2: [doi:10.5281/zenodo.24049546](https://doi.org/10.5281/zenodo.24049546); v1.1: [doi:10.5281/zenodo.23890260](https://doi.org/10.5281/zenodo.23890260); v1.0, as first submitted: [doi:10.5281/zenodo.23838150](https://doi.org/10.5281/zenodo.23838150)).

**3D paper (2026):** *Threshold, nucleation and disorder pinning in a chiral three-dimensional network of phase links with a conserved budget* — preprint v1.2 [doi:10.5281/zenodo.24865487](https://doi.org/10.5281/zenodo.24865487) (v1.1: [doi:10.5281/zenodo.24723231](https://doi.org/10.5281/zenodo.24723231); v1.0: [doi:10.5281/zenodo.24599194](https://doi.org/10.5281/zenodo.24599194)); code, criteria and results in [`3d/`](3d/README.md), release v3d-1.2 [doi:10.5281/zenodo.24865259](https://doi.org/10.5281/zenodo.24865259) (v3d-1.1: [doi:10.5281/zenodo.24723196](https://doi.org/10.5281/zenodo.24723196); v3d-1.0: [doi:10.5281/zenodo.24598603](https://doi.org/10.5281/zenodo.24598603)).

**Light paper (2026):** *Light from threads: an emergent compact U(1) gauge theory on a tetrahedral network, and what it does not give* — preprint v1.0 [doi:10.5281/zenodo.25239595](https://doi.org/10.5281/zenodo.25239595); code, criteria and results in [`light/`](light/README.md), release v-light-1.0 [doi:10.5281/zenodo.25238758](https://doi.org/10.5281/zenodo.25238758).

**Companion papers (separate code archives on Zenodo):** *Alice strings read soft photons: Z₂ defects of an SO(5) order parameter on a lattice of links* — preprint v1.1 [doi:10.5281/zenodo.24619931](https://doi.org/10.5281/zenodo.24619931), code and data v1.1 [doi:10.5281/zenodo.24619965](https://doi.org/10.5281/zenodo.24619965) (v1.0: [doi:10.5281/zenodo.24226818](https://doi.org/10.5281/zenodo.24226818), code [doi:10.5281/zenodo.24227473](https://doi.org/10.5281/zenodo.24227473)); *Ordered domains born from self-sustained lattice chaos: a sharp supply window and frozen coarsening* — preprint, all versions [doi:10.5281/zenodo.24161170](https://doi.org/10.5281/zenodo.24161170).

Names of quantities in the source follow the paper.

## Install and check

```
pip install -r requirements.txt
python3 tests/test_quick.py        # ~30 s: compiled force = numpy force; model boils at L = 48
```

## Redraw the figures (no simulation needed)

```
for f in paper/fig*.py; do python3 $f; done     # writes figures/*.pdf and *.png from data/
```

`data/` holds only the files the figures read (5 MB). Set `NM_DATA` to use another data folder, e.g. your own `runs/out`.

## Reproduce the numbers

Scripts in `runs/` (see `runs/README.md`). Reference parameters of model v1: L = 96, n = 100, s₀ = 3.5, β = 1.5, λ_c = 1.3, ε₀ = 3, h = 0.3,
κ = 1, elastic ℓ = 8, γ = 0.01, lattice arrows (`sk=4 ln=0`), RK4 with dt = 0.005. Times are wall-clock on 4 cores for all seeds of a row where measured; — means not measured.

| Paper | Number(s) | Run | Analysis | Time |
|---|---|---|---|---|
| Sec. 3 | dt-convergence | `runs/dt.sh 1..4` | `src/cmp175.py` | 14 min |
| Sec. 4.1, Fig. 2 | budget window | `runs/window.sh sk=4 ln=0 seed=S s0=X`, `runs/sizeL.sh 72 1` | `src/ana130.py` | — |
| Sec. 4.2, Fig. 3 | trigger, 41 % flat nodes, ≥ 73 nodes, AUC 0.97 | `runs/birth.sh 1..4` | `src/birth111.py`, `bist112.py`, `sel113.py` (env `SNPAT`) | 8 min |
| Sec. 4.3, Fig. 4 | coexistence, P-map, size vs L | `runs/sizeL.sh L S` | `src/ana139.py` | — |
| Sec. 4.4, Fig. 5 | Φ★ only in domains, confinement 42–55 % | `runs/light.sh 1 1` | `src/ph145.py <..._g91.npz> 0.02` | 26 min + 10 min |
| Sec. 4.4 | dispersion ω = ck[1 − (ka)²/96] | — | `src/disp124.py 24` | — |
| Sec. 4.5, Fig. 6 | vortices, planted lifetime 14–48 | `runs/matter.sh 1.5 1`, `runs/matter.sh 1.5 1 100` | `src/ana174.py`, `life174.py`, `wall174.py` | 60 min |
| Sec. 4.6, Fig. 7 | hole seeds a domain: R ≥ 8, q ≥ 0.3; first domain at the hole 3/3 | `runs/hole.sh 48 4.5 SEED R Q` (R = 2–12, Q = 0.05–0.9), `runs/hole.sh 72 3.5 SEED 8 0.6` | `src/ana177.py runs/out/hole_L48` | ≈ 40 min (66 runs) |
| Sec. 4.7, Fig. 10 | variant keeps a vortex; vortex = Alice string, photon splits as AB flux ½ | `runs/variant.sh S`, `runs/alice.sh synthetic`, `runs/alice.sh real S` | `src/hol284.py`, `src/ana285.py`, `src/ana286.py`, `paper/fig10_alice.py` (data in `data/r285`, `data/r286`) | ≈ 2.5 h per seed + 20 min |
| Sec. 4.3, Fig. 4 (Statistics) | window on 7–8 seeds; arrest vs P in v1 seed-dependent (0.3–0.6); merging is not Ostwald ripening | `runs/stats.sh TAG L S0 SEED GAMMA TT` (44 runs, header of the script) | `paper/fig9_stats.py` (data in `data/r178`) | ≈ 75 min on 4 cores |
| Sec. 4.7 (295) | vortex moves as a relativistic particle: m ≈ 1.05 E₀, Lorentz contraction, time dilation | — | `src/ext/r291`–`r294` (as run) | — |
| Sec. 4.8, Fig. 11 | exchange of two vortices with a live director: one odd quantum ±π/2, two quanta (one per vortex) −1 (fermion) | — | `src/ext/r313/eff.py`, `src/ext/r319`, `src/ext/r320` (relax, hess, braid), `paper/fig11_exchange.py` (data in `data/r320`) | ≈ 1 h |
| Sec. 4.9, Fig. 12 | relics of domain birth: frozen disclinations, merger scars ×9, long-lived vortex on a disclination, slower birth → more relics | `runs/director.sh 1 800`, `runs/director.sh 2 800`, `runs/director.sh S 800 0`, `runs/director.sh 3..6` | `src/ext/r321`, `src/ext/r322` (`ana322.py`, `ana322b.py`), `paper/fig12_relics.py` (data in `data/r321`, `data/r322`) | several hours per seed at T = 800 (one core) |
| Sec. 4.10 | order of the network: amorphous Matrix gives no worlds; defect threshold ≈ 12 %; competing threads give tetrahedra, not a lattice | — | `src/ext/r315`, `src/ext/r317`, `src/ext/r318` (as run) | — |
| Sec. 4.7, Fig. 9 (v1.4) | budget window of the variant: upper edge 4.0–4.25, many domains at 3.5–4.0 (8 seeds per budget); coarsening pinned by random arrows, lattice arrows merge; ℓ_τ scan, twin runs, T = 1200 | `src/v14/r335/job.sh`, `src/v14/r348/job.sh`, `job1200.sh`, `src/v14/r353/job.sh` (as run) | `src/v14/r335/ana335.py`, `src/v14/r348/ana348.py`, `src/v14/r353/ana353.py`, `paper/fig13_window_pinning.py` (data in `data/v14`) | — |
| Sec. 5.1 (v1.4) | disclination bends light as a 2+1 point mass; droplet cheaper on a cone; candidate postulate deficit = 8πG·E; link length from intensity | — | `src/v14/r343`–`r345`, `src/v14/r347`, `src/v14/r352` (as run; data in `data/v14`) | — |
| Sec. 5.2 (v1.4) | 3D test of the variant (Kuhn tetrahedra, L = 16): no domains | `src/v14/r351/job.sh` | `src/v14/r351/ana351.py` (data in `data/v14/r351`) | — |
| Sec. 5.1, Fig. 8a | Nordtvedt effect | — | `src/ff155.py K 0.006`, K = 0, 1, 4, 8 | — |
| Sec. 5.2, Fig. 8b | 3D islands | `src/rg4ck.py` (3D, tetrahedral) | `src/ana170.py` | ≈ 4 h per seed (L = 24) |

## Licence

MIT, see `LICENSE`.
