"""(497) квантові нитки, крок 1: лінійні перевірки на ґратці Куна (код петель з rq351f).
а) ранг curl 4-петель; б) низ спектра curl^T curl (фотонні гілки); в) частка петель 2+2 за стрілами tau."""
import sys; sys.path.insert(0, "/mnt/project-files/model/s52/r351"); sys.path.insert(0, "/mnt/project-files/model/s52")
import numpy as np, rq351f as R, fabgen as G
for L in (4, 6):
    f = G.FabricG(L, "tet"); Q = R.quads(f); mod = R.MQ(f, Q, 0.0, 1.0, 0.3, 1.0, 2.13); mod.links()
    C = np.zeros((len(Q), f.m))
    for j in range(4): C[np.arange(len(Q)), mod.E[j]] += mod.S[j]
    r = np.linalg.matrix_rank(C); print("L", L, "m", f.m, "rank", r, "ker", f.m - r, "gauge+harm", f.n - 1 + 3)
    tau = G.tau_cubic(L, 4.0, 1); hd = tau[f.head] > tau[f.tail]; fw = np.zeros(len(Q), int)
    for j in range(4): fw += (mod.S[j]*np.where(hd[mod.E[j]], 1, -1) > 0)
    print(" forward per loop", np.unique(fw, return_counts=True))
    if L == 6:
        w = np.sort(np.linalg.eigvalsh(C.T @ C)); print(" low nonzero", np.round(w[w > 1e-8][:30], 3))
