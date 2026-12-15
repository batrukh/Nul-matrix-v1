"""(506) Вільний фотон на ґратці Куна: дисперсія ω(k) двох поляризацій з гаусової дії ref500 (усі плакети з вагою 1).
Гамільтоново: ω² = власні значення B(k) = M_s(k)† M_s(k) (просторові 4-петлі → 7 типів ниток), електрична частина — 1 на нитку (часові плакети ref500)."""
import sys, numpy as np
sys.path.insert(0, '/mnt/project-files/model/s52/q3e'); import ref500 as r
def Bk(lat, k):
    offs, P = r.cells(lat); ns = len(offs)
    Ps = [c for c in P if all(i < ns for i, _, _ in c)]
    M = np.zeros((len(Ps), ns), complex)
    for c, cell in enumerate(Ps):
        for i, s, sg in cell: M[c, i] += sg*np.exp(1j*np.dot(k, s[:3]))
    # нитка типу i між x і x+o_i: фаза центру нитки не потрібна (калібровка)
    return M.conj().T @ M, offs
def modes(lat, k):
    B, offs = Bk(lat, np.asarray(k, float)); w = np.linalg.eigvalsh(B); return np.sqrt(np.clip(w, 0, None))
if __name__ == "__main__":
    for lat in ("cubic", "kuhn"):
        print(lat, "k=0:", np.round(modes(lat, [0, 0, 0]), 4))
        for d in ([0, 0, 1], [1, 1, 1], [1, -1, 0], [1, 1, 0], [1, 1, -2]):
            n = np.array(d, float); n /= np.linalg.norm(n)
            print(" dir", d, "k=0.05:", np.round(modes(lat, 0.05*n), 5))
