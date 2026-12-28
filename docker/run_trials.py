"""Headless trials with the authors' JAXMPPIController; logs states for evaluate.py.

usage: run_trials.py CASE FIRST_SEED LAST_SEED   (writes $OUT_DIR/CASE_FIRST_LAST.npz)
CASE = env1|env2|env2paper _ csc|nodb|std|free _ K
  csc  CSC-MPPI, authors' code       nodb  the same with execute_dbscan=False
  std  standard MPPI, reconstructed  free  std without the collision penalty (control)
"""
import math
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import util.util as util
from constraint.constraint import Constraint
from solver.jax_mppi import JAXMPPIController

DT = 0.03
RADIUS = 0.1
MAX_STEPS = 1500
SHARED_CONSTRAINT = Constraint(robot_radius=RADIUS)  # one object, so JAX compiles once
ENVS = {
    "env1": dict(start=[-1.0, -1.0, math.pi / 2], goal=[2.0, 2.0, math.pi / 2, 1.0], lam=0.01, eps=10.0,
                 obstacles=[[-1.0, 0.0, 0.3], [0.0, 1.0, 0.4], [1.5, 0.7, 0.5]], moving=True),
    "env2": dict(start=[-0.85, 0.0, 0.0], goal=[1.0, 0.0, 0.0, 1.0], lam=0.7, eps=5.0,
                 obstacles=[[0.0, 0.0, 0.5]], moving=False),
}
ENVS["env2paper"] = dict(ENVS["env2"], start=[-1.0, 0.0, 0.0])


class StandardMPPI(JAXMPPIController):
    """Not in the repository: built from the authors' own functions, two of which their code leaves commented out
    (clipping of the samples, 1e4 collision penalty). No constraint update, no DBSCAN."""

    use_penalty = True

    def compute_control_input(self):
        cls = JAXMPPIController
        u = self.u_prev
        noise, self.key = cls.generate_noise_and_sampling(self.key, self.batch_size, self.time_step)
        v = cls.apply_constraint(u + noise, self.min_v, self.max_v)
        trajectory = cls.predict_trajectory(self.state, v, self.dt)
        cost = cls.compute_total_cost(trajectory, v, u, self.ref_path, self.stage_cost_weight,
                                      self.terminal_cost_weight, self.robot_radius, self.obstacles,
                                      self.sigma_inv_diag, self.param_gamma)
        if self.use_penalty:
            cost = cost + cls.compute_collision_penalty(trajectory[:, :, 0], trajectory[:, :, 1],
                                                        self.robot_radius, self.obstacles)
        self.step = 0
        self.u_prev = cls.compute_opt_u(cost, v - u, u, self.param_lambda)
        return self.u_prev[0], self.u_prev, trajectory


def make_controller(env, method, batch, seed):
    cls = JAXMPPIController if method in ("csc", "nodb") else StandardMPPI
    obstacles = jnp.array(env["obstacles"], dtype=jnp.float32)
    ctrl = cls(
        delta_t=DT, max_vx=0.5, max_wz=3.0, time_step=30, batch_size=batch,
        sigma=jnp.array([[0.1, 0.0], [0.0, 1.0]]), ref_path=jnp.array(env["goal"]),
        param_lambda=env["lam"], param_alpha=0.98, param_exploration=0.0,
        stage_cost_weight=jnp.array([10.0, 10.0, 0.0, 0.0]),
        terminal_cost_weight=jnp.array([50.0, 50.0, 50.0, 0.0]),
        obstacles=obstacles, obstacles_types=["circle"] * len(env["obstacles"]), robot_radius=RADIUS,
        rho_nu_max=jnp.array([0.4, 0.4]), rho_nu_min=jnp.array([0.4, 0.4]), eta=0.6,
        eps=env["eps"], min_samples=2, execute_dbscan=(method == "csc"))
    ctrl.constraint_model = SHARED_CONSTRAINT
    ctrl.key = jax.random.PRNGKey(seed)
    if method == "free":
        ctrl.use_penalty = False
    return ctrl


def run_trial(case, seed):
    env_name, method, batch = case.split("_")
    env = ENVS[env_name]
    ctrl = make_controller(env, method, int(batch), seed)
    goal, tol = jnp.array(env["goal"]), jnp.array([0.15, 0.25])
    state = jnp.array(env["start"])
    states, obs_x, opts, times, iters = [np.array(state)], [float(ctrl.obstacles[0, 0])], [], [], []
    label = "timeout"
    for _ in range(MAX_STEPS):
        ctrl.set_state(state)
        t0 = time.perf_counter()
        u, _, _ = ctrl.compute_control_input()
        u.block_until_ready()
        times.append(time.perf_counter() - t0)
        iters.append(int(ctrl.step))
        opts.append(np.array(ctrl.predict_cluster_trajectory(state, ctrl.u_prev, DT))[:, :2])
        if env["moving"]:
            ctrl.move_obstacle()
        ctrl.set_zero()
        state = util.compute_next_state(state, u, DT)
        states.append(np.array(state))
        obs_x.append(float(ctrl.obstacles[0, 0]))
        ctrl.set_state(state)
        try:
            ctrl.check_collision()
        except RuntimeError:
            label = "collision"
            break
        if bool(util.goal_check(state, goal, tol)):
            label = "goal"
            break
    return dict(label=label, states=np.array(states), obs_x=np.array(obs_x), opts=np.array(opts),
                times=np.array(times), iters=np.array(iters))


def main():
    case, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    out = {}
    t0 = time.time()
    for seed in range(first, last + 1):
        for key, value in run_trial(case, seed).items():
            out[f"{seed}/{key}"] = value
        print(case, seed, out[f"{seed}/label"], len(out[f"{seed}/times"]), "steps, max iterations",
              out[f"{seed}/iters"].max(), f"{time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(os.path.join(os.environ["OUT_DIR"], f"{case}_{first:03d}_{last:03d}.npz"), **out)


if __name__ == "__main__":
    main()
