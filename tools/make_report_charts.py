"""
Charts for reports/PERFORMANCE_REPORT.md, drawn ONLY from measured
result files in reports/results/. Needs matplotlib (dev only).

    python tools/make_report_charts.py
"""

import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "reports" / "results"
FIG = ROOT / "reports" / "figures"
BLUE, ORANGE = "#2a78d6", "#eb6834"      # categorical slots 1 and 2
INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def waiting_charts():
    data = json.loads((RES / "waiting_time_raw.json").read_text())
    summary = []
    for run in data["runs"]:
        lat = run["detection_latency_ms"] / 1000
        red = [s for s in run["samples"] if s[2] > 0]          # arrived on red/yellow
        base = [s[2] / 1000 for s in red]
        gc = [s[3] / 1000 for s in red]
        summary.append({
            "detection_latency_s": lat, "arrivals_on_red": len(red),
            "arrivals_total": len(run["samples"]),
            "static_mean_s": round(statistics.mean(base), 1), "static_median_s": statistics.median(base),
            "static_max_s": max(base),
            "gc_mean_s": round(statistics.mean(gc), 1), "gc_median_s": statistics.median(gc),
            "gc_max_s": max(gc),
            "gc_slower_cases": sum(1 for s in red if s[3] > s[2]),
            "gc_slower_max_extra_s": max([(s[3] - s[2]) / 1000 for s in red if s[3] > s[2]] or [0]),
        })

        if lat == 1.0:
            fig, ax = plt.subplots(figsize=(8, 3.6), dpi=140)
            south = [s for s in run["samples"] if s[0] == "SOUTH"]
            xs = [s[1] / 1000 for s in south]
            ax.plot(xs, [s[2] / 1000 for s in south], color=BLUE, linewidth=2, label="Static fixed timer")
            ax.plot(xs, [s[3] / 1000 for s in south], color=ORANGE, linewidth=2, label="GreenCorridor")
            ax.set_xlabel("Ambulance arrival time within the 116 s normal cycle (s)", color=INK, fontsize=9)
            ax.set_ylabel("Wait until SOUTH is green (s)", color=INK, fontsize=9)
            ax.set_title("Ambulance on SOUTH: waiting time vs arrival moment (detection latency 1 s)",
                         color=INK, fontsize=10, loc="left")
            ax.legend(frameon=False, fontsize=9, labelcolor=INK)
            style(ax)
            fig.tight_layout()
            fig.savefig(FIG / "waiting_time_south.png")
            plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=140)
    labels = [f"{s['detection_latency_s']:g} s" for s in summary]
    x = range(len(summary))
    w = 0.36
    b1 = ax.bar([i - w / 2 - 0.01 for i in x], [s["static_mean_s"] for s in summary], w, color=BLUE,
                label="Static fixed timer")
    b2 = ax.bar([i + w / 2 + 0.01 for i in x], [s["gc_mean_s"] for s in summary], w, color=ORANGE,
                label="GreenCorridor")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{bar.get_height():.1f}",
                    ha="center", fontsize=8, color=INK)
    ax.set_xticks(list(x), labels)
    ax.set_xlabel("Assumed detection latency (arrival -> confirmed)", color=INK, fontsize=9)
    ax.set_ylabel("Mean wait (s)", color=INK, fontsize=9)
    ax.set_title("Mean ambulance waiting time, arrivals on red (4 directions x 116 s)", color=INK,
                 fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "waiting_time_mean.png")
    plt.close(fig)
    (RES / "waiting_time_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    print(json.dumps(waiting_charts(), indent=2))


if __name__ == "__main__":
    main()
