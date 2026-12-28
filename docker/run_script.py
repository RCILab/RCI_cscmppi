"""Run the unmodified main/env1.py or env2.py headless: matplotlib's timer is replaced by a plain loop, the clock seed
by a given one, and perf_counter by a constant so that the 0.1 s limit cannot stop it. Prints the script's own path
length, to compare with run_trials.py for the same seed. The drawing (update_plot, no effect on the state) is skipped. usage: run_script.py env1 SEED"""
import runpy
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from plot.simenv1 import SIMULATIONENV1  # noqa: E402
from plot.simenv2 import SIMULATIONENV2  # noqa: E402

STATE = {}


class LoopAnimation:
    def __init__(self, fig, func, **_):
        STATE.update(fig=fig, func=func)


def loop():
    func = STATE["func"]
    frame = 0
    while plt.fignum_exists(STATE["fig"].number) and frame < 1500:
        func(frame)
        frame += 1
    print(f"[script] frames {frame} path {float(func.__globals__['total_distance']):.4f} m")


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    animation.FuncAnimation = LoopAnimation
    plt.show = loop
    SIMULATIONENV1.update_plot = SIMULATIONENV2.update_plot = lambda *_, **__: None
    time.time = lambda: seed
    time.perf_counter = lambda: 0.0
    runpy.run_path(f"/app/main/{name}.py", run_name="__main__")


if __name__ == "__main__":
    main()
