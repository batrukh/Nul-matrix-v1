"""(3D v1.2) rq383g з (а) ρmin/δ з env RHOMIN/DELTA (fastpatch_v), (б) вимиканням α при t ≥ AOFF (env; за замовч. ніколи).
Лічильник часу — у кроках step (RK4 кроку dt); ck вимкнено для гілки AOFF (ck=1000), прогін ≈5 хв."""
import os; os.environ["NB"] = "0"; os.environ.setdefault("DELTA", "1e-6")
import sys; sys.path[:0] = ["/mnt/project-files/model/s52/r3dv12", "/mnt/project-files/model/s52/r396"]
import fastpatch_v as fastpatch; fastpatch.install()
AOFF = float(os.environ.get("AOFF", "1e9"))
import local60 as _LC
_b = _LC.Loc.step
def _step(s, z, psi, dt):
    s._tt = getattr(s, "_tt", 0.0) + dt
    if s._tt >= AOFF and not getattr(s, "_off", False):
        s.cc = 1 + 0j; s._off = True; print("AOFF at", round(s._tt, 4), flush=True)
    return _b(s, z, psi, dt)
_LC.Loc.step = _step
exec(open("/mnt/project-files/model/s52/r383/rq383.py").read())
