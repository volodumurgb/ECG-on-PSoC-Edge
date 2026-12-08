"""Tables and plots for the held-out subjects from evaluate.py output.

    python analysis/report.py --run results/main
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as c  # noqa: E402

PRIMARY = "pleth_3"   # chosen on development subjects before looking at the test subjects
GATE = 0.875          # regularity threshold, chosen on development subjects
NAMES = {"device": "Embedded C (causal)", "msptdfast": "MSPTDfast offline (neurokit2)",
         "elgendi": "Elgendi offline (neurokit2)"}
COLORS = {"device": "#2a78d6", "msptdfast": "#eb6834", "elgendi": "#1baf7a"}
MARKERS = {"device": "o", "msptdfast": "s", "elgendi": "^"}


def table(frame):
    head = "| " + " | ".join(map(str, frame.columns)) + " |\n|" + "---|" * len(frame.columns)
    return head + "\n" + "\n".join("| " + " | ".join(map(str, row)) + " |" for row in frame.values)


def per_subject_difference(records, other, activity, rng):
    """Mean F1 difference device - other (points) with a subject bootstrap 95 % interval."""
    pivot = records[(records.channel == PRIMARY) & (records.activity == activity)].pivot(
        index="subject", columns="detector", values="f1")
    d = 100 * (pivot["device"] - pivot[other]).to_numpy()
    means = rng.choice(d, (10000, len(d))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return f"{d.mean():+.1f} [{low:+.1f}, {high:+.1f}]"


def style(ax):
    ax.grid(axis="y", color="#e5e5e2", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    run = pathlib.Path(parser.parse_args().run)
    records = pd.read_csv(run / "records.csv")
    windows = pd.read_csv(run / "windows.csv")
    records = records[records.subject.isin(c.TEST)]
    windows = windows[windows.subject.isin(c.TEST)]
    detectors = [d for d in NAMES if d in set(records.detector)]
    out = ["# Generated tables (held-out subjects 12-22)", ""]

    rows = []
    for activity in c.ACTIVITIES:
        for d in detectors:
            r = records[(records.channel == PRIMARY) & (records.activity == activity) & (records.detector == d)]
            w = windows[(windows.channel == PRIMARY) & (windows.activity == activity) & (windows.detector == d)]
            error = (w.hr_det - w.hr_ref).abs()
            rows.append([activity, NAMES[d], f"{100 * r.f1.median():.1f}",
                         f"{100 * r.f1.quantile(.25):.1f}-{100 * r.f1.quantile(.75):.1f}",
                         f"{100 * r.f1.min():.1f}", f"{100 * r.se.median():.1f}",
                         f"{100 * r.ppv.median():.1f}", f"{r.jitter_ms.median():.0f}",
                         f"{error.mean():.2f}", int(error.isna().sum())])
    out += [f"## Beat detection, {PRIMARY} (11 records per cell)", "",
            table(pd.DataFrame(rows, columns=[
                "activity", "detector", "median F1 %", "F1 IQR", "worst F1", "median Se %",
                "median PPV %", "timing MAD ms", "20 s HR MAE bpm", "windows without HR"])), ""]

    rng = np.random.default_rng(0)
    rows = [[a, NAMES[o], per_subject_difference(records, o, a, rng)]
            for a in c.ACTIVITIES for o in detectors if o != "device"]
    out += ["## Paired F1 difference, embedded minus comparator (points, mean [95 % bootstrap])", "",
            table(pd.DataFrame(rows, columns=["activity", "comparator", "difference"])), ""]

    per_channel = (records.groupby(["channel", "activity", "detector"]).f1.median() * 100).unstack([1, 2])
    rows = [[ch] + [f"{per_channel.loc[ch][(a, 'device')]:.1f}" for a in c.ACTIVITIES] for ch in c.CHANNELS]
    out += ["## Embedded detector by channel, median F1 %", "",
            table(pd.DataFrame(rows, columns=["channel", *c.ACTIVITIES])), ""]

    device = windows[(windows.detector == "device") & (windows.channel == PRIMARY)].dropna(
        subset=["recent_ref_hr"]).copy()
    device["error"] = (device.shown_hr - device.recent_ref_hr).abs()
    rows = []
    for activity in [*c.ACTIVITIES, "all"]:
        a = device if activity == "all" else device[device.activity == activity]
        for label, k in (("any HR shown", a[a.shown_hr > 0]),
                         (f"regularity >= {GATE}", a[(a.shown_hr > 0) & (a.shown_regularity >= GATE)])):
            rows.append([activity, label, f"{100 * len(k) / len(a):.0f}", f"{k.error.mean():.2f}",
                         f"{k.error.median():.2f}", f"{100 * (k.error > 5).mean():.1f}",
                         f"{100 * (k.error > 10).mean():.1f}"])
    out += ["## Heart rate as reported by the embedded code (sampled every 20 s)", "",
            table(pd.DataFrame(rows, columns=[
                "activity", "filter", "coverage %", "MAE bpm", "median error", "> 5 bpm %", "> 10 bpm %"])), ""]

    all_primary = windows[windows.channel == PRIMARY].copy()
    edges = [0, 0.05, 0.15, 0.3, 0.6, np.inf]
    labels = ["<0.05", "0.05-0.15", "0.15-0.3", "0.3-0.6", ">0.6"]
    all_primary["motion"] = pd.cut(all_primary.acc_std_g, edges, labels=labels, right=False)
    motion = all_primary.groupby(["motion", "detector"], observed=False).f1.mean().unstack() * 100
    counts = all_primary[all_primary.detector == "device"].motion.value_counts().reindex(labels)
    rows = [[m, int(counts[m])] + [f"{motion.loc[m][d]:.1f}" for d in detectors] for m in labels]
    out += ["## Mean 20 s window F1 % by motion (std of acceleration magnitude, g)", "",
            table(pd.DataFrame(rows, columns=["acc std g", "windows", *[NAMES[d] for d in detectors]])), ""]
    (run / "TABLES.md").write_text("\n".join(out), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for offset, d in zip((-0.22, 0, 0.22), detectors):
        for i, activity in enumerate(c.ACTIVITIES):
            v = 100 * records[(records.channel == PRIMARY) & (records.activity == activity)
                              & (records.detector == d)].f1.to_numpy()
            ax.scatter(np.full(len(v), i + offset), v, s=18, color=COLORS[d], marker=MARKERS[d],
                       alpha=0.65, linewidths=0, label=NAMES[d] if i == 0 else None)
            ax.hlines(np.median(v), i + offset - 0.09, i + offset + 0.09, color="#1a1a19", linewidth=2)
    ax.set_xticks(range(3), c.ACTIVITIES)
    ax.set_ylabel("Beat F1 per record (%)")
    ax.set_title(f"Held-out subjects, {PRIMARY}; black bar = median", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    style(ax)
    fig.tight_layout()
    fig.savefig(run / "f1_by_activity.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150)
    thresholds = np.arange(0, 1.001, 0.125)
    kept = [device[(device.shown_hr > 0) & (device.shown_regularity >= t)] for t in thresholds]
    for ax, values, label in (
            (axes[0], [100 * len(k) / len(device) for k in kept], "Coverage (%)"),
            (axes[1], [k.error.mean() for k in kept], "HR mean absolute error (bpm)")):
        ax.plot(thresholds, values, color=COLORS["device"], linewidth=2, marker="o", markersize=5)
        ax.axvline(GATE, color="#8a8a86", linewidth=1, linestyle="--")
        ax.set_xlabel("Minimum regularity to accept HR")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        style(ax)
    fig.suptitle("Regularity gate on held-out subjects (dashed: chosen threshold)", fontsize=10)
    fig.tight_layout()
    fig.savefig(run / "hr_gate.png")
    print("\n".join(out))


if __name__ == "__main__":
    main()
