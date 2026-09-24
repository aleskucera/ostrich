"""Compare hard / enum / per-step-MC gradients (mode_enum.py) and the
whole-trajectory referee (bundled_gradient.py, grazing_big.json)."""
import json, pathlib, sys
import numpy as np
R = pathlib.Path(__file__).resolve().parent / "results"

def load(name):
    p = R / name
    return json.load(open(p)) if p.exists() else None

def cmp(g, ref):
    g = np.asarray(g).ravel(); ref = np.asarray(ref).ravel()
    return (float(g @ ref / (np.linalg.norm(g) * np.linalg.norm(ref))),
            float(np.linalg.norm(g - ref) / np.linalg.norm(ref)), float(np.linalg.norm(g)))

prefix = sys.argv[1] if len(sys.argv) > 1 else "fw_"
for s in ["0.05", "0.02"]:
    hard = load(f"{prefix}hard_s{s}.json"); enum = load(f"{prefix}enum_s{s}.json"); ps = load(f"{prefix}perstep_s{s}.json"); tr = load(f"{prefix}traj_s{s}.json")
    if not (hard and enum and ps):
        print(f"sigma={s}: incomplete"); continue
    ref_ps = np.array(ps["grad_mean"]); ref_tr = np.array(tr["grad_mean"]) if tr else None
    if tr: print(f"   whole-trajectory MC referee: |g|={np.linalg.norm(ref_tr):.4f} se={tr['spread']:.3f} ({tr['args']['repeats']} draws)")
    print(f"== sigma={s}  per-step MC referee |g|={np.linalg.norm(ref_ps):.4f} spread={ps['spread']:.3f} "
          f"({ps['args']['draws_per_step']} draws/step x {ps['args']['repeats']} repeats)")
    for name, d in [("hard", hard), ("enum", enum)]:
        c, e, n = cmp(d["grad_mean"], ref_ps)
        line = f"   {name:5s} vs per-step referee : cos={c:+.4f} rel_err={e:.3f} |g|={n:.4f} spread={d['spread']:.3f}"
        if ref_tr is not None:
            c2, e2, _ = cmp(d["grad_mean"], ref_tr)
            line += f" | vs whole-traj referee: cos={c2:+.4f} rel_err={e2:.3f}"
        print(line)
    if ref_tr is not None:
        c, e, n = cmp(ref_ps, ref_tr)
        print(f"   per-step referee vs whole-traj referee: cos={c:+.4f} rel_err={e:.3f} (|traj ref|={np.linalg.norm(ref_tr):.4f})")
    if enum.get("diag_last"):
        nm = np.array([d["modes"] for d in enum["diag_last"]]); nc = np.array([d["contested"] for d in enum["diag_last"]])
        print(f"   enum: modes/step mean {nm.mean():.2f} max {nm.max()}, contested contacts/step mean {nc.mean():.2f} max {nc.max()}, "
              f"extra adjoint solves per trajectory {int((nm - 1).sum())}")
