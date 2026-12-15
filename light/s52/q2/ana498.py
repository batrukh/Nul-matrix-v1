import json, numpy as np, collections
R = [json.loads(l) for l in open("/mnt/project-files/model/s52/q2/res498.jsonl")]
beta = 1.3; w = beta + np.sqrt(beta**2 - 1); fpp = 1 - beta/w; K = 2*beta*w**3
G = collections.defaultdict(list)
for r in R: G[(r["Lx"], r["Ly"], r["hbar"], r["M"], r["wx"])].append(r)
print("Lx Ly hbar M wx n | gap mean±sd | omega_harm | 3eps(1-2|d|/3) | cosP mean±sd | E0 mean | edge max")
for k in sorted(G):
    rs = G[k]; gap = np.array([r["gap"] for r in rs]); cp = np.array([r["cosP"] for r in rs]); E0 = np.array([r["E"][0] for r in rs])
    eps = rs[0]["eps"]; d = abs(rs[0]["delta"]); om = np.sqrt(2*eps*K*2)
    print(k, len(rs), "| %.3f±%.3f" % (gap.mean(), gap.std()), "| %.2f" % om, "| %.2f" % (eps*(3 - 2*d)), "| %.4f±%.4f" % (cp.mean(), cp.std()), "| %.3f" % E0.mean(), "| %.1e" % max(r["edge_weight"] for r in rs), " delta %.3f" % rs[0]["delta"])
# winding energy per seed
print("winding E_w = E0(wx=1)-E0(wx=0)")
for (Lx, Ly, h, M) in sorted({(a, b, c, d) for a, b, c, d, _ in G}):
    a = {r["seed"]: r["E"][0] for r in G.get((Lx, Ly, h, M, 0), [])}; b = {r["seed"]: r["E"][0] for r in G.get((Lx, Ly, h, M, 1), [])}
    s = sorted(set(a) & set(b))
    if s:
        ew = np.array([b[i] - a[i] for i in s]); eps = G[(Lx, Ly, h, M, 0)][0]["eps"]
        print(Lx, Ly, h, M, "n", len(s), "E_w %.3f±%.3f" % (ew.mean(), ew.std()), "E_w/eps %.3f" % (ew.mean()/eps))
