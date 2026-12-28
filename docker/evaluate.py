"""Scores the logged trials with own float64 code (no JAX, nothing from the repository)."""
import glob
import math
import os
import sys

import numpy as np

RADIUS = 0.1
OBSTACLES = {"env1": [[-1.0, 0.0, 0.3], [0.0, 1.0, 0.4], [1.5, 0.7, 0.5]], "env2": [[0.0, 0.0, 0.5]]}


def wilson(k, n, z=1.96):
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{100 * max(0, mid - half):.1f}-{100 * min(1, mid + half):.1f}"


def clearance(points, obs_x, obstacles):
    """Smallest distance to the inflated obstacles; the first obstacle is at obs_x."""
    best = np.full(points.shape[:-1], np.inf)
    for i, (cx, cy, r) in enumerate(obstacles):
        cx = obs_x if i == 0 else cx
        best = np.minimum(best, np.hypot(points[..., 0] - cx, points[..., 1] - cy) - r - RADIUS)
    return best


def score(trial, obstacles):
    s = trial["states"].astype(float)[:, :2]
    ox = trial["obs_x"].astype(float)
    w = np.linspace(0, 1, 11)[:, None]
    fine = (1 - w[..., None]) * s[None, :-1] + w[..., None] * s[None, 1:]
    fine_ox = (1 - w) * ox[None, :-1] + w * ox[None, 1:]
    opt = clearance(trial["opts"].astype(float), ox[:-1, None], obstacles).min(axis=1)
    return dict(label=str(trial["label"]), length=np.hypot(*np.diff(s, axis=0).T).sum(), end=s[-1],
                clear=clearance(s, ox, obstacles).min(), fine=clearance(fine, fine_ox, obstacles).min(),
                opt=opt, ms=1000 * np.median(trial["times"][1:]), capped=int((trial["iters"] >= 5000).sum()),
                sig=s[min(20, len(s) - 1)].tobytes())


def report(name, rows, env):
    n = len(rows)
    count = {k: sum(r["label"] == k for r in rows) for k in ("collision", "goal", "timeout")}
    own = sum(r["fine"] < -1e-3 for r in rows)
    lengths = [r["length"] for r in rows if r["label"] == "goal"]
    text = (f"{name:26s} n={n:3d} collision {count['collision']:3d} ({100 * count['collision'] / n:5.1f} %, CI "
            f"{wilson(count['collision'], n)}) goal {count['goal']:3d} timeout {count['timeout']:3d} | own check {own:3d}"
            f" | min clearance {1000 * min(r['fine'] for r in rows):7.2f} mm | path ")
    text += f"{np.mean(lengths):.3f} +- {np.std(lengths):.3f} m" if lengths else "-"
    text += (f" | distinct {len({r['sig'] for r in rows})} | step {np.median([r['ms'] for r in rows]):.1f} ms"
             f" | steps at 5000 iterations {sum(r['capped'] for r in rows)}")
    if env == "env2":
        steps = np.concatenate([r["opt"] for r in rows])
        for tol in (0.001, 0.0, 0.01):
            sat = sum((r["opt"] >= -tol).all() for r in rows)
            text += (f"\n{'':26s} optimal trajectory satisfied, tolerance {1000 * tol:g} mm: trials {sat}/{n}"
                     f" ({100 * sat / n:.0f} %, CI {wilson(sat, n)}), steps {100 * (steps >= -tol).mean():.2f} %")
        text += f"\n{'':26s} deepest optimal trajectory {-1000 * steps.min():.1f} mm"
    print(text)
    return dict(count, n=n, length=np.mean(lengths) if lengths else math.nan,
                sat=sum((r["opt"] >= -1e-3).all() for r in rows) / n)


def verdict(res):
    """Checks A-E of criterion.txt on the paper-size samples; needs all the cases of demo.sh."""
    csc, std = ([res[f"env1_{m}_{k}"] for k in (20, 50, 300)] for m in ("csc", "std"))
    dbscan, without = res["env2_csc_300"], res["env2_nodb_300"]
    safe = all(r["collision"] == 0 for r in csc)
    checks = {
        "A no collision, all arrive (Env1)": safe and all(r["goal"] == r["n"] for r in csc),
        "B path lengths within 10 %, K=300 shortest":
            all(abs(r["length"] / ref - 1) < 0.1 for r, ref in zip(csc, (4.766, 4.629, 4.476)))
            and csc[2]["length"] == min(r["length"] for r in csc),
        "C no collision (Env2)": dbscan["collision"] == without["collision"] == 0,
        "D satisfaction 100 % with DBSCAN, less without": dbscan["sat"] == 1 and without["sat"] < 1,
        "E reconstructed standard MPPI collides more, less so with larger K (information)":
            all(s["collision"] / s["n"] > c["collision"] / c["n"] for s, c in zip(std, csc))
            and std[0]["collision"] > std[1]["collision"] > std[2]["collision"],
        "control: without constraint or penalty it collides": res["env1_free_300"]["collision"] > 0,
    }
    for name, good in checks.items():
        print(f"[demo] {'holds' if good else 'FAILS'}: {name}")
    good = [v for k, v in checks.items() if not k.startswith("E")]
    print("[demo] RESULT:", "PASS" if all(good) else "PARTIAL" if safe or checks["C no collision (Env2)"] else "FAIL")


def main():
    data = {}
    for path in sorted(glob.glob(os.path.join(sys.argv[1], "env*.npz"))):
        case = "_".join(os.path.basename(path).split("_")[:3])
        with np.load(path) as z:
            for key in z.files:
                seed, field = key.split("/")
                data.setdefault(case, {}).setdefault(int(seed), {})[field] = z[key]
    results = {}
    for case, trials in data.items():
        env = case.split("_")[0][:4]
        rows = {seed: score(trials[seed], OBSTACLES[env]) for seed in sorted(trials)}
        first = 20 if env == "env1" else 10
        paper = [r for s, r in rows.items() if s < first]
        if paper:
            results[case] = report(case + " (first)", paper, env)
        if len(rows) > len(paper):
            report(case + " (all)", list(rows.values()), env)
    needed = {f"env1_{m}_{k}" for m in ("csc", "std") for k in (20, 50, 300)}
    if needed | {"env1_free_300", "env2_csc_300", "env2_nodb_300"} <= results.keys():
        verdict(results)


if __name__ == "__main__":
    main()
