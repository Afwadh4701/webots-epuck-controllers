"""Read the three original recordings and illustrate the controller logic offline."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evolutionary-control/controllers/epuck_starter"))
from fitness import step_reward

INK = "#122E44"
SLATE = "#465C70"
TEAL = "#00786D"
ORANGE = "#B95016"
BLUE = "#3673AF"
VIOLET = "#7754A1"
GRID = "#DFE8EC"
FILES = {"line": "State_ID", "light-long": "Mode_ID", "light-short": "Mode_ID"}


def recording(name):
    path = ROOT / "data" / f"{name}.csv"
    with path.open(encoding="utf-8") as stream:
        columns = stream.readline().strip().split(",")
        values = np.loadtxt(stream, delimiter=",", usecols=(0, columns.index(FILES[name])))
    time, modes = values.T
    if not np.isfinite(values).all() or not np.all(np.diff(time) > 0):
        raise ValueError(f"Invalid samples or timestamps in {name}")
    if not np.isin(modes, range(4)).all():
        raise ValueError(f"Unexpected state in {name}")
    return time, modes.astype(int)


def segments(time, modes):
    """Yield the first sample and the next transition time for each state."""
    starts = np.r_[0, np.flatnonzero(np.diff(modes)) + 1]
    for index, target in zip(starts, np.r_[starts[1:], len(modes)]):
        yield time[index], time[min(target, len(modes) - 1)], modes[index]


def score(gap=0, proximity=0, sensor=0):
    """One synthetic sample at fixed mean output, with a dark centre sensor."""
    inputs = [0.0, 1.0, 0.0] + [0.0] * 8
    inputs[3 + sensor] = proximity
    return step_reward(inputs, 0.5 + gap / 2, 0.5 - gap / 2)[0]


def canvas(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, pad=7, colors=SLATE)
    ax.xaxis.label.set_color(SLATE)


def figures(time, modes):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": INK, "axes.titleweight": "bold",
                         "axes.titlecolor": INK, "axes.labelpad": 9})
    folder = ROOT / "docs"
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.subplots_adjust(left=.075, right=.963, bottom=.22, top=.69, wspace=.29)
    fig.text(.036, .90, "How the robot earns a reward", weight="bold", size=19)
    fig.text(.036, .825, "Single-step examples with the centre sensor on the line and mean wheel output fixed at 0.5.",
             color=SLATE, size=11)
    for ax in (a, b):
        canvas(ax)
        ax.axhline(0, color="#9DB1BD", linewidth=1)
    x = np.linspace(0, 1, 301)
    y = [score(gap=d) for d in x]
    a.plot(x, y, lw=3, color=TEAL)
    a.fill_between(x, y, alpha=.08, color=TEAL)
    a.set(xlim=(0, 1.02), ylim=(-.05, 1.64), yticks=[0, .5, 1, 1.5],
          xlabel="Absolute difference in wheel outputs")
    a.set_title("Turning reduces the reward", loc="left", pad=10, fontsize=12)
    a.scatter([.5], [score(gap=.5)], color=TEAL, s=38, zorder=5)
    a.annotate("12.5% of the straight-line\nreward at a gap of 0.5",
               (.5, score(gap=.5)), xytext=(.37, .92), color=TEAL, weight="bold",
               arrowprops={"arrowstyle": "-", "color": TEAL, "shrinkB": 6})
    p = np.linspace(0, .70, 701)
    for sensor, name, color, style in [(2, "Side (ps2)", BLUE, "-"), (0, "Front (ps0)", ORANGE, "--")]:
        b.step(p, [score(proximity=t, sensor=sensor) for t in p], where="pre",
               label=name, color=color, lw=2.7, linestyle=style)
    b.set(xlim=(0, .70), ylim=(-1.14, 1.7), yticks=[-1, 0, 1, 1.5],
          xticks=[0, .20, .30, .55, .70], xlabel="Normalised proximity reading")
    b.set_title("Obstacle direction matters", loc="left", pad=10, fontsize=12)
    b.legend(frameon=False, loc="lower left", fontsize=9)
    b.text(.56, -.72, "Penalty", color=INK, fontsize=9, weight="bold")
    fig.text(.036, .036, "Vertical axes show reward per step. Each example starts with the proximity penalty cleared.",
             color=SLATE, size=9)
    fig.savefig(folder / "fitness.png", dpi=160, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 3.65))
    fig.subplots_adjust(left=.17, right=.95, top=.72, bottom=.22)
    fig.text(.035, .87, "Two detours in a 60-second recording", weight="bold", size=17)
    fig.text(.035, .775, "The controller returned from wall following to line following at 22.048 s and 48.320 s.",
             color=SLATE, size=10.5)
    for row in range(4):
        ax.barh(row, 60, height=.60, color="#EFF4F7")
    for start, stop, mode in segments(time, modes):
        ax.barh(mode, stop-start, left=start, height=.60, color=[TEAL, ORANGE, BLUE, VIOLET][mode])
    ax.set(yticks=range(4), yticklabels=["Follow line", "Turn", "Follow wall", "Search for line"],
           xlim=(0, 60), ylim=(3.5, -.5), xticks=range(0, 61, 5), xlabel="Simulation time (s)")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors=SLATE)
    fig.savefig(folder / "line-states.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    print("Recording       Samples   Last time   Mode 0    Mode 1    Mode 2    Mode 3")
    for name in FILES:
        time, modes = recording(name)
        counts = np.bincount(modes, minlength=4)
        shares = "  ".join(f"{v:7.2%}" for v in counts / len(modes))
        print(f"{name:15} {len(time):7} {time[-1]:10.2f}s  {shares}")
    time, modes = recording("line")
    print("\nFirst time in each state (seconds)")
    for start, _, mode in segments(time, modes):
        print(f"{start:7.3f}  {['follow line', 'turn', 'follow wall', 'search'][mode]}")
    figures(time, modes)


if __name__ == "__main__":
    main()
