---
venue: IROS
year: 2025
repo: RCILab__RCI_cscmppi
url: https://github.com/RCILab/RCI_cscmppi
commit: 4fdabeb
paper: "CSC-MPPI: A Novel Constrained MPPI Framework with DBSCAN for Reliable Obstacle Avoidance"
languages: Python (JAX)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (criterion.txt, run_trials.py, evaluate.py, run_script.py, demo.sh, shim/cuml)
base_image: python:3.10.18-slim-bookworm
gpu_required: optional
data: none (simulation in the code)
demo: "Table II and Environment 2 at the paper's sample sizes or more (20 seeds per case), headless, own scoring, plus a control without constraint"
run_command: docker build -t cscmppi . && docker run --rm --init --network none cscmppi
result: partial
result_detail: "CSC-MPPI, Env1, the paper's 20 trials: 0 collisions at K=20/50/300, paths 4.715/4.630/4.459 m (paper 4.766/4.629/4.476), one K=20 trial never arrives; 100 trials: 1/0/0 collisions (the one is a 5 um touch). Env2: 0/100 collisions, but DBSCAN makes no difference to the constraint satisfaction (100 % vs 100 % in 10 trials, 98 vs 97 % in 100; paper 100 vs 80 %) and 12 of 100 trials miss the goal pose. Standard MPPI is not in the repository (own reconstruction: 58/29/17 % collisions; paper 80/50/30 %)"
fixes: "cuml (RAPIDS, GPU) replaced by a small package that forwards to scikit-learn's DBSCAN; matplotlib animation replaced by a headless runner; recorded seeds instead of the clock"
image_size: 893 MB
build_minutes: 1
work_minutes: 70
date: "2026-12-28"
---

## Summary

CSC-MPPI is a sampling controller for a mobile robot: sampled trajectories are pushed out of the obstacles by primal-dual gradient steps, grouped with DBSCAN, and the best group gives the control. We ran the authors' controller with the parameters of `env1.py` and `env2.py` on the CPU. The main claim holds: practically no collisions, with the path lengths of Table II. The benefit of DBSCAN in Environment 2 did not appear, and some trials never reach the goal pose. The result is **partial**: two of the checks fixed before the first run fail.

## Repository

- `solver/jax_mppi.py` (method), `main/env1.py`, `main/env2.py` (one trial each, in a matplotlib window), no licence file, no saved results.
- **Standard MPPI, the baseline of Table II, cannot be selected.** The clipping of the samples and the 10^4 collision penalty are commented out in the solver.
- Differences from the paper: `env2.py` starts at x = -0.85 (paper -1.0); the constraint uses obstacle radius plus robot radius (Eq. 18 only r). The moving obstacle agrees (0.016 m per 0.03 s = 0.53 m/s, stops at x = 0.5).

## Steps

1. Criterion written before the first run (`docker/criterion.txt`): labels, 1500-step limit, checks A to E and a control.
2. Image with JAX 0.5.3 (CPU). `cuml` needs a recent NVIDIA GPU, so `docker/shim/cuml` forwards to scikit-learn, the import the authors left commented out. With `min_samples=2`, counting the point itself, there are no border points, so the clusters should be the same for both libraries; we could not run cuml to confirm it.
3. `run_trials.py` calls the authors' controller with a new object and `PRNGKey(seed)` per trial. The script's stop when a step takes over 0.1 s was not applied, since it depends on the computer (10 of 118 049 CSC-MPPI steps in Environment 1 were slower).
4. Check of the runner: the unmodified `env1.py` and `env2.py`, run headless with the same seeds (drawing skipped), give the same number of steps and the same path length within 0.1 mm (4 of 4 trials).
5. Standard MPPI **reconstructed by us** from the authors' functions, with the two commented-out parts active and no constraint update or DBSCAN.
6. `evaluate.py` recomputes clearances (also between steps) and lengths from the logged states with separate code. After the first scored run we fixed a crash in it (no trials in the first seeds) and added the printed verdict; labels and limits did not change.

## Result

Environment 1, the paper's 20 trials and then 100 (Wilson 95 % interval):

| Method, K | Collisions paper | ours, 20 | ours, 100 | Path paper (m) | ours, 20 | ours, 100 | Not arrived, 100 |
|---|---|---|---|---|---|---|---|
| CSC-MPPI 20 | 0 % | 0 % | 1 % (0.2-5.4) | 4.766 | 4.715 | 4.783 | 3 |
| CSC-MPPI 50 | 0 % | 0 % | 0 % (0-3.7) | 4.629 | 4.630 | 4.615 | 0 |
| CSC-MPPI 300 | 0 % | 0 % | 0 % (0-3.7) | 4.476 | 4.459 | 4.463 | 0 |
| Standard 20 (ours) | 80 % | 70 % | 58 % (48-67) | 4.822 | 5.059 | 4.748 | 1 |
| Standard 50 (ours) | 50 % | 25 % | 29 % (21-39) | 4.755 | 4.579 | 4.559 | 0 |
| Standard 300 (ours) | 30 % | 20 % | 17 % (11-26) | 4.848 | 4.593 | 4.580 | 0 |

- The one CSC-MPPI collision (K=20, seed 99) is a 5 micrometre overlap, in a step where the constraint loop stopped at its limit of 5000 iterations.
- Control: without constraint or penalty, 17 of 20 trials collide in Environment 1 and 10 of 10 in Environment 2.

Environment 2 (K = 300). "Satisfied" = all 30 states of the optimal trajectory outside the obstacle at every step of the trial, 1 mm tolerance:

| Start, variant | Collisions, 100 | Satisfied, 10 | Satisfied, 100 | Strict (0 mm), 100 | Not arrived, 100 |
|---|---|---|---|---|---|
| Paper, with / without DBSCAN | 0 % / 0 % (10 trials) | 100 % / 80 % | - | - | - |
| -0.85 (script), with DBSCAN | 0 | 100 % | 98 % | 71 % | 12 |
| -0.85 (script), without | 0 | 100 % | 97 % | 72 % | 12 |
| -1.0 (paper), with DBSCAN | 0 | 100 % | 98 % | 66 % | 15 |
| -1.0 (paper), without | 0 | 100 % | 99 % | 74 % | 10 |

The violations are at most 1.5 mm deep at the script's start, with or without DBSCAN. The paper does not say how it counts satisfaction or with what tolerance.

| Check | Outcome |
|---|---|
| A: Env1, no collision and all 20 arrive | **fails**: no collisions, but seed 7 at K=20 does not arrive |
| B: path within 10 %, K=300 shortest | holds (within 1.1 %) |
| C: Env2, no collision | holds |
| D: Env2, satisfaction higher with DBSCAN | **fails**: no difference |
| E: standard MPPI collides more, less with larger K (information only) | holds, with lower rates than the paper |
| Control collides | holds |

Trials that do not arrive get past the obstacles and then keep moving within 0.5 m of the goal until the step limit (45 s; a normal trip takes about 10 s). The robot cannot reverse and must meet 0.15 m and 0.25 rad together. The paper does not mention such trials.

The default demo, run afterwards with the same seeds, gave the same counts and lengths. Median step on the CPU 4 to 13 ms for CSC-MPPI in Environment 1 and 1 to 2 ms for our standard MPPI (machine load 2 to 6; paper, RTX 4060: 8.9 and 1.7 ms); not a speed comparison.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/RCILab__RCI_cscmppi.git
cd RCILab__RCI_cscmppi
docker build -t cscmppi .
docker run --rm --init --network none cscmppi                          # about 10 minutes, prints the checks
docker run --rm --init --network none -e LAST=99 cscmppi               # 100 trials per case
docker run --rm --init --network none cscmppi python docker/run_script.py env1 1000   # the authors' script, headless
```

The demo prints `[demo] RESULT: PARTIAL`: checks A and D fail, as above.

## Limitations / notes

- The baseline is our reconstruction, so its rates are not a test of the paper's numbers. The authors' version may differ, for example in the clipping.
- scikit-learn instead of cuml, CPU instead of GPU; random numbers and seeds are not the authors'.
- The real-robot experiment was not attempted (no LIMO robot, no code for it in the repository).
- The repository has no licence; the image is not published.

## Test of this branch

Made on 2026-12-28 on a second computer, on the CPU with 2 cores.

- **Default demo** (5 minutes): the same collisions, arrivals and checks as above, so again `RESULT: PARTIAL` (A and D fail). CSC-MPPI paths in Environment 1: 4.715, 4.630 and 4.458 m. Only our own baseline differs a little: its mean path is 4.689 m at K=20 (5.059 m above) and 4.578 m at K=50.
- **Environment 2, 100 trials per case**: no collision in 400 trials. Not arrived: 11 with and 12 without DBSCAN from x = -0.85, 16 and 9 from x = -1.0. Satisfied with 1 mm tolerance: 98, 97, 98 and 99 %.
- **cuml and scikit-learn give identical clusters.** We saved the input of DBSCAN in all steps of 14 trials (5 in Environment 2, 3 in Environment 1 for each K) and ran cuml 26.12 on a GPU (RTX 3090): the same labels in 4574 of 4574 steps. This confirms the assumption in step 2.
- **Other readings of "satisfied".** From the saved trials we computed 19 readings for each of the two starts: tolerances from 0 to 10 mm, on the distance or on its square, only some of the steps or states, also between the states, obstacle radius without the robot radius, arrived trials only. None gives 100 % with and 80 % without DBSCAN. With zero tolerance the variant without DBSCAN has 8 of the first 10 trials, but the one with DBSCAN has 8 (x = -0.85) or 6 (x = -1.0) of 10, and in 100 trials there is no difference (71 and 72, 68 and 73).
- **Other settings.** With the collision penalty active, as in the branch `torch-devel`, 100 and 100 trials of 100 are satisfied with DBSCAN and 97 and 99 without (1 mm; the two starts). With lambda = 5, 20 and 100 (start -1.0, 20 trials each) all trials are satisfied in both variants, and most do not arrive.
- **What DBSCAN groups.** Its input is the mean linear velocity, the mean angular velocity and the cost, without scaling, with eps = 5 or 10. In the same 14 trials the largest spread of the mean angular velocity in a step was 2.5 rad/s, so it is always below eps. The cost alone gives the same labels in 4571 of 4574 steps. In Environment 2 there was one single cluster in 989 of 1216 steps, and in the 26 steps with at least 30 samples to each side (mean angular velocity beyond 0.3 rad/s, limits chosen by us) one cluster always held samples of both sides.
- **Trials that do not arrive.** Applied to the saved trajectories, a position tolerance of 0.25 m instead of 0.15 m would end all 24 that we examined (Environment 1, K=20, seed 7, and the 23 from x = -0.85); 0.2 m, the tolerance of the paper's real robot, would end 18 of them.
- **scikit-learn as a fallback.** With `try`/`except ImportError` around the `cuml` import, and without `docker/shim`, 15 trials have exactly the same trajectories as with it.

## Reviewer note (2026-12-28)

Collisions, arrivals, path lengths and constraint satisfaction were recomputed from the saved trajectories with separate code; all counts and lengths in the tables agree, the 100 seeds give 100 different trajectories per case, and the criterion file is unchanged since before the first run. The commented-out clipping and penalty were confirmed in `solver/jax_mppi.py`.
