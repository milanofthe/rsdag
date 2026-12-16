"""The README's benchmark figures from the CSVs in docs/bench/data.

    python3 docs/bench/plot.py

Writes docs/bench/*.svg and *.png, both on a transparent background.
scripts/bench.sh measures the CSVs afresh and runs this; the plots alone
redraw from the committed ones.
"""
import csv
import os
import sys
from collections import namedtuple
from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
sys.path.insert(0, os.path.join(HERE, ".."))
from style import AMBER, BLUE, FONT, GREEN, GREY, PURPLE  # noqa: E402

STYLE = {
    "font.family": FONT,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GREY,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "svg.fonttype": "none",
    "svg.hashsalt": "rsdag",
    "figure.facecolor": "none",
    "axes.facecolor": "none",
    "savefig.transparent": True,
    "text.color": GREY,
    "axes.labelcolor": GREY,
    "axes.titlecolor": GREY,
    "axes.edgecolor": GREY,
    "xtick.color": GREY,
    "ytick.color": GREY,
    "legend.labelcolor": GREY,
    "hatch.linewidth": 1.0,
}
plt.rcParams.update(STYLE)
ASCII_TEXT_ONLY = {"axes.unicode_minus": False}
plt.rcParams.update(ASCII_TEXT_ONLY)


def rows(name):
    with open(os.path.join(DATA, name), newline="") as f:
        return list(csv.DictReader(f))


def key(fig, colors, styles, y=-0.06):
    """One legend under the figure (at `y`, in figure coordinates): a colour
    per series, then the line and marker styles."""
    handles = [Line2D([], [], color=c, lw=2, label=l) for l, c in colors]
    handles += [Line2D([], [], color=GREY, ls=ls, marker=m, ms=4, label=l) for l, ls, m in styles]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, y))


def save(fig, name):
    """`name`.svg and `name`.png, both on a transparent background."""
    fig.tight_layout()
    svg = StringIO()
    fig.savefig(svg, format="svg", bbox_inches="tight", metadata={"Date": None})
    trimmed_svg = "\n".join(line.rstrip() for line in svg.getvalue().splitlines())
    (Path(HERE) / f"{name}.svg").write_text(trimmed_svg + "\n", encoding="utf-8")
    fig.savefig(Path(HERE) / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def ops():
    r = rows("ops.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for vocab, color in (("ring", BLUE), ("elementary", AMBER), ("full", GREEN)):
        sel = [x for x in r if x["vocab"] == vocab]
        n = [int(x["ops"]) for x in sel]
        a.plot(n, [float(x["interp_ns_per_op"]) for x in sel], "o--", color=color, ms=4, label=f"{vocab}, interpreter")
        a.plot(n, [float(x["native_ns_per_op"]) for x in sel], "o-", color=color, ms=4, label=f"{vocab}, native")
        b.plot(n, [float(x["tape_compile_ns_per_op"]) for x in sel], "o--", color=color, ms=4, label=f"{vocab}, tape")
        b.plot(n, [float(x["compile_ns_per_op"]) for x in sel], "o-", color=color, ms=4, label=f"{vocab}, native")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("ops in the program"); a.set_ylabel("ns per op")
    a.set_title("Evaluation")
    b.set_xscale("log")
    b.set_xlabel("ops in the program"); b.set_ylabel("ns per op")
    b.set_title("Compile")
    key(fig, (("ring", BLUE), ("elementary", AMBER), ("full", GREEN)),
        (("native", "-", "o"), ("interpreter, tape", "--", "o")))
    save(fig, "ops")


def dense():
    r = rows("dense.csv")
    fig, a = plt.subplots(1, 1, figsize=(4.6, 3.2))
    kernels = (("gemv", BLUE), ("gemm", AMBER), ("solve", GREEN))
    for kernel, color in kernels:
        sel = [x for x in r if x["kernel"] == kernel]
        a.plot([int(x["n"]) for x in sel], [float(x["gflops"]) for x in sel], "o-", color=color, ms=4)
    a.set_xscale("log")
    a.set_xlabel("n (n by n)"); a.set_ylabel("GF/s, one core")
    a.set_title("Dense kernels")
    key(fig, kernels, ())
    save(fig, "dense")


def matrices():
    """Small matrices through a tape (matrices.csv): `A x`, `A B` and
    `A \\ b` of n by n inputs, one instance and sixteen of one shape (the
    solves batched), per instance, interpreted and native."""
    r = rows("matrices.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    kinds = (("gemv", "A x", BLUE), ("gemm", "A B", AMBER), ("solve", "A \\ b", GREEN))
    for a, (count, title) in zip(axes, (("1", "One instance"), ("16", "Sixteen instances"))):
        for kind, _, color in kinds:
            sel = [x for x in r if x["kind"] == kind and x["instances"] == count]
            n = [int(x["n"]) for x in sel]
            a.plot(n, [float(x["native_ns"]) for x in sel], "o-", color=color, ms=4)
            a.plot(n, [float(x["interp_ns"]) for x in sel], "o--", color=color, ms=4)
        a.set_xscale("log", base=2); a.set_yscale("log")
        a.set_xticks([2, 4, 8, 16, 32]); a.set_xticklabels(["2", "4", "8", "16", "32"])
        a.set_xlabel("n (n by n)")
        a.set_title(title)
    axes[0].set_ylabel("ns per instance")
    key(fig, [(label, color) for _, label, color in kinds],
        (("native", "-", "o"), ("interpreter", "--", "o")))
    save(fig, "matrices")


def hierarchy():
    """One instance of a wide body (hierarchy.csv): each stage over the
    body's width, every output a call over one argument list."""
    r = rows("hierarchy.csv")
    n = [int(x["n"]) for x in r]
    fig, a = plt.subplots(1, 1, figsize=(4.6, 3.2))
    stages = (("calls", GREY, ("build_ms",)), ("Jacobian", BLUE, ("jacobian_ms",)),
              ("x' = 0, specialized", AMBER, ("substitute_ms", "specialize_ms")),
              ("program", GREEN, ("program_ms",)))
    for label, color, cols in stages:
        ms = [sum(float(x[c]) for c in cols) for x in r]
        a.plot(n, ms, "o-", color=color, ms=4, label=label)
    a.set_xscale("log"); a.set_yscale("log")
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_xlabel("circuit nodes in the body (one instance)"); a.set_ylabel("ms")
    a.set_title("A wide body, called once")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=2, fontsize=9, frameon=False)
    save(fig, "hierarchy")


def compare():
    """Compare direct scalar calls, warm Python calls and the first result."""
    from models import BATCHES, BUILDS, CIRCUITS, MODELS, PAIRS, ROTATION, ROUNDS

    times = {}
    nnz = {}
    seeds = {"setup": (42, 43), "compare": (42, 43), "direct": range(42, 49)}
    for kind, runs in seeds.items():
        for seed in runs:
            for row in rows(f"{kind}-{seed}.csv"):
                name = row["model"]
                batch = int(row.get("batch", 0))
                key = kind, name, row["method"], batch, seed, int(row["round"])
                if key in times:
                    raise ValueError(f"Duplicate measurement for {key}")
                if kind == "setup":
                    times[key] = int(row["total_ns"]) / 1e6
                else:
                    if nnz.setdefault(name, row["nnz"]) != row["nnz"]:
                        raise ValueError(f"Inconsistent Jacobian for {name}")
                    times[key] = int(row["ns"]) / int(row["calls"]) / batch

    def panel(filename, titles, series, batches, height):
        kind = "compare" if filename == "interpreters" else filename
        ticks, unit, decimals = {
            "direct": ([30, 100, 1000, 10000], "ns per scalar call", 1),
            "compare": ([100, 1000, 10000], "ns per state vector", 0),
            "setup": ([0.1, 1, 10, 100], "ms to first result", 2),
        }[kind]
        fig, axes = plt.subplots(1, 2, figsize=(9.5, height), sharex=True, sharey=True)
        for ax, title, tools, batch in zip(axes, titles, series, batches, strict=True):
            y = 0
            for name in MODELS:
                methods = [t for t in tools if t != "OpenVAF" or name in CIRCUITS]
                if ax is axes[0]:
                    center = y + (len(methods) - 1) / 2
                    ax.text(-0.06, center - 0.48, name, transform=ax.get_yaxis_transform(),
                            ha="right", va="center", weight="bold")
                    ax.text(-0.06, center + 0.48, f"{nnz[name]} entries", fontsize=10,
                            transform=ax.get_yaxis_transform(), ha="right", va="center")
                for tool in methods:
                    color, marker = tools[tool]
                    count = ROUNDS if batch else BUILDS
                    values = [[times.pop((kind, name, tool, batch, seed, r))
                               for r in range(1, count + 1)] for seed in seeds[kind]]
                    if kind == "direct":
                        runs = np.median(values, axis=1)
                        lo, med, hi = min(runs), np.median(runs), max(runs)
                    else:
                        lo, med, hi = np.percentile(values, [25, 50, 75])
                    ax.hlines(y, lo, hi, color=color, lw=2)
                    ax.plot(med, y, marker, markerfacecolor="none", markeredgecolor=color,
                            markeredgewidth=1.6, ms=7)
                    label = f"{med:,.{decimals}f}"
                    ax.text(1.25, y, label, ha="right", va="center", fontsize=11,
                            transform=ax.get_yaxis_transform())
                    y += 1
                if name != list(MODELS)[-1]:
                    ax.axhline(y - 0.1, color=GREY, lw=0.6, alpha=0.4)
                    y += 0.8
            ax.set_title(title, fontsize=12, weight="bold", pad=10)
            ax.set_xscale("log")
            ax.set_xticks(ticks, [f"{v:,}" for v in ticks])
            ax.set_ylim(y - 0.25, -0.75)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.set_xlabel(unit)
            ax.minorticks_off()
        handles = [Line2D([], [], marker=m, color=c, markerfacecolor="none",
                          markeredgewidth=1.6, ls="", label=k)
                   for k, (c, m) in (series[0] | series[1]).items()]
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
                   bbox_to_anchor=(0.54, 1.075))
        save(fig, filename)

    tape = {PAIRS[0]: (BLUE, "o"), PAIRS[1]: (AMBER, "s")}
    native = {PAIRS[2]: (BLUE, "o"), PAIRS[3]: (AMBER, "s")}
    compiled = native | {"JAX": (GREEN, "^"), "OpenVAF": (PURPLE, "D")}
    titles = ("One state vector", f"Batch of {BATCHES[1]}")
    panel("direct", ("Interpreted", "Compiled"), (tape, native), (ROTATION, ROTATION), 4.7)
    panel("compare", titles, (compiled, compiled), BATCHES, 6.5)
    panel("interpreters", titles, (tape, tape), BATCHES, 4.7)
    panel("setup", ("Interpreted", "Native"), (tape, native), (0, 0), 4.7)
    if times:
        raise ValueError("Unexpected comparison rows")


def modules():
    """rsdag against CasADi and JAX on SANE's circuits (modules_rsdag.csv,
    modules_other.csv): the residual and its Jacobian per call, and the
    setup each takes (differentiation and compilation), with the parameters
    as inputs and as constants; the twelve BSIM4 amplifiers as their median
    and range. rsdag's interpreter (hatched) runs the same tape as its
    native code."""
    native = rows("modules_rsdag.csv")
    foreign = rows("modules_other.csv")
    ours = {x["module"]: x for x in native}
    other = {(x["module"], x["tool"]): x for x in foreign}
    cas_in, cas = "CasADi (parameter inputs)", "CasADi"
    expected = {(m, tool) for m in ours for tool in (cas_in, cas, "JAX")}
    if not ours or len(ours) != len(native) or len(other) != len(foreign) or other.keys() != expected:
        raise ValueError("Each circuit needs exactly one row per tool and parameter mode")
    limits = set()
    for (m, tool), row in other.items():
        if row["states"] != ours[m]["states"]:
            raise ValueError(f"{m} {tool} has a different state count")
        status = row["status"]
        if status != "ok":
            if tool != "JAX" or not status.startswith("over "):
                raise ValueError(f"{m} {tool} failed: {status}")
            limits.add(status)
        for kind in ("f", "j"):
            setup, call = row[f"setup_{kind}_s"], row[f"call_{kind}_us"]
            if bool(setup) != bool(call) or (status == "ok" and not setup):
                raise ValueError(f"{m} {tool} has incomplete {kind} timings")
    amps = set(ours) - {"ua741", "ring_psp103"}
    groups = [("uA741, BJT", {"ua741"} & ours.keys()),
              ("PSP103 ring", {"ring_psp103"} & ours.keys()),
              (f"BSIM4 amplifiers ({len(amps)})", amps)]
    groups = [(label, mods) for label, mods in groups if mods]

    def ours_col(col, scale=1.0):
        return lambda m: [float(ours[m][col]) * scale]

    def other_col(tool, col, scale=1.0):
        return lambda m: [float(other[m, tool][col]) * scale] if other[m, tool][col] else []

    ms = 1e3
    Bar = namedtuple("Bar", "label color parameters_constant hatch call_f_us call_j_us setup_f_ms setup_j_ms")
    bars = tuple(Bar(*b) for b in (
        ("rsdag", BLUE, False, "////",
         ours_col("call_f_interp_us"), ours_col("call_j_interp_us"),
         ours_col("setup_f_interp_s", ms), ours_col("setup_j_interp_s", ms)),
        ("rsdag", BLUE, False, None,
         ours_col("call_f_native_us"), ours_col("call_j_native_us"),
         ours_col("setup_f_native_s", ms), ours_col("setup_j_native_s", ms)),
        ("CasADi", AMBER, False, None,
         other_col(cas_in, "call_f_us"), other_col(cas_in, "call_j_us"),
         other_col(cas_in, "setup_f_s", ms), other_col(cas_in, "setup_j_s", ms)),
        ("rsdag", BLUE, True, None,
         ours_col("call_f_folded_us"), ours_col("call_j_folded_us"),
         ours_col("setup_f_folded_s", ms), ours_col("setup_j_folded_s", ms)),
        ("CasADi", AMBER, True, None,
         other_col(cas, "call_f_us"), other_col(cas, "call_j_us"),
         other_col(cas, "setup_f_s", ms), other_col(cas, "setup_j_s", ms)),
        ("JAX", GREEN, True, None,
         other_col("JAX", "call_f_us"), other_col("JAX", "call_j_us"),
         other_col("JAX", "setup_f_s", ms), other_col("JAX", "setup_j_s", ms)),
    ))
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4), sharey="row")
    width = 0.13
    panels = ((axes[0, 0], "Residual, per call", "call_f_us"), (axes[0, 1], "Jacobian, per call", "call_j_us"),
              (axes[1, 0], "Residual, setup", "setup_f_ms"), (axes[1, 1], "Jacobian, setup", "setup_j_ms"))
    for a, title, measure in panels:
        for gi, (_, mods) in enumerate(groups):
            for bi, bar in enumerate(bars):
                vals = [v for m in mods for v in getattr(bar, measure)(m)]
                x = gi + (bi - (len(bars) - 1) / 2) * width
                if len(vals) != len(mods):
                    a.text(x, 1.2, "x", color=bar.color, ha="center", va="bottom", fontsize=9)
                    continue
                med = float(np.median(vals))
                a.bar(x, med, width * 0.9, facecolor=bar.color if bar.parameters_constant else "none",
                      edgecolor=bar.color, linewidth=1.2, hatch=bar.hatch)
                if len(vals) > 1:
                    a.errorbar(x, med, yerr=[[med - min(vals)], [max(vals) - med]], color=GREY,
                               lw=0.8, capsize=2)
        a.set_yscale("log")
        a.set_xticks(range(len(groups)))
        a.set_xticklabels([g[0] for g in groups], fontsize=8)
        a.set_title(title)
        a.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("microseconds")
    axes[1, 0].set_ylabel("milliseconds")
    key(fig, (("rsdag", BLUE), ("CasADi", AMBER), ("JAX", GREEN)), (), y=-0.015)
    handles = [Patch(fc="none", ec=GREY, lw=1.2, label="parameters as inputs"),
               Patch(fc=GREY, ec=GREY, label="parameters as constants"),
               Patch(fc="none", ec=GREY, lw=1.2, hatch="////", label="rsdag interpreter")]
    if limits:
        label = "incomplete (JAX process " + " or ".join(sorted(limits)) + " per circuit)"
        handles.append(Line2D([], [], color=GREY, marker="$x$", ls="", label=label))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.05))
    save(fig, "modules")


if __name__ == "__main__":
    ops()
    dense()
    matrices()
    hierarchy()
    names = ["ops", "dense", "matrices", "hierarchy"]
    compare()
    names.extend(("direct", "compare", "interpreters", "setup"))
    if os.path.exists(os.path.join(DATA, "modules_other.csv")):
        modules()
        names.append("modules")
    print("wrote", ", ".join(f"docs/bench/{n}.svg/.png" for n in names))
