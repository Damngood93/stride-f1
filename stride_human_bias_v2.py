"""
stride_human_bias_v2.py
========================
Regenerates the human bias figure using only late-stint STRIDE flags
(flag_lap >= 55% of stint duration) — these are genuine cliff warnings,
not early false positives on fresh tyres.

Run:
    cd ~/Desktop/IIT_PROJECT/pythonProject
    python stride_human_bias_v2.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE    = os.path.expanduser("~/Desktop/IIT_PROJECT/pythonProject")
IN_CSV  = os.path.join(BASE, "logs", "stride_bias", "human_bias_delays.csv")
OUT_DIR = os.path.join(BASE, "logs", "stride_bias")

def main():
    df = pd.read_csv(IN_CSV)
    df["flag_pct"] = df["flag_lap"] / df["pit_lap"]

    # Late-stint flags only: flag in last 45% of stint
    late = df[df["flag_pct"] >= 0.55].copy()
    delays = late["delay"].values
    n = len(late)

    median_d   = np.median(delays)
    mean_d     = np.mean(delays)
    pct_3      = (delays <= 3).mean() * 100
    pct_5      = (delays <= 5).mean() * 100

    print(f"Late-stint flags: {n} stints")
    print(f"Median delay:     {median_d:.1f} laps")
    print(f"Mean delay:       {mean_d:.1f} laps")
    print(f"Within 3 laps:    {pct_3:.1f}%")
    print(f"Within 5 laps:    {pct_5:.1f}%")

    # ── FIGURE ────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.patch.set_facecolor("#0d0d0d")

    # Left: histogram
    ax = axes[0]
    ax.set_facecolor("#111111")

    max_d = min(int(delays.max()), 20)
    bin_centers = np.arange(0, max_d + 1)
    counts = np.array([(delays == d).sum() for d in bin_centers])

    colors = []
    for d in bin_centers:
        if d <= 2:   colors.append("#2ecc71")
        elif d <= 5: colors.append("#f39c12")
        else:        colors.append("#e74c3c")

    ax.bar(bin_centers, counts, color=colors,
           edgecolor="#333", linewidth=0.5, width=0.8)
    ax.axvline(median_d, color="white", lw=2,
               linestyle="--", label=f"Median = {median_d:.0f} laps")

    ax.text(0.97, 0.97,
            f"N = {n} stints\n"
            f"(flag in last 45% of stint)\n"
            f"Median = {median_d:.0f} laps\n"
            f"Mean = {mean_d:.1f} laps\n"
            f"{pct_3:.0f}% within 3 laps\n"
            f"{pct_5:.0f}% within 5 laps",
            transform=ax.transAxes, color="white", fontsize=9,
            va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.4",
                      facecolor="#1a1a1a", edgecolor="#555"))

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#2ecc71", label="0–2 laps (immediate)"),
        Patch(facecolor="#f39c12", label="3–5 laps (moderate)"),
        Patch(facecolor="#e74c3c", label="6+ laps (late)"),
        plt.Line2D([0],[0], color="white", lw=2, linestyle="--",
                   label=f"Median = {median_d:.0f} laps"),
    ]
    ax.legend(handles=legend_elements, facecolor="#0d0d0d",
              labelcolor="white", fontsize=8, loc="upper left")

    ax.set_xlabel("Laps between STRIDE flag and actual pit stop",
                  color="white", fontsize=11)
    ax.set_ylabel("Number of stints", color="white", fontsize=11)
    ax.set_title(
        "Team Reaction Delay to STRIDE Cliff Signal\n"
        "2023 Season (22 races) — Late-Stint Flags Only",
        color="white", fontsize=11, fontweight="bold")
    ax.tick_params(colors="white")
    ax.set_xlim(-0.5, max_d + 0.5)
    for spine in ["top","right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom","left"]:
        ax.spines[spine].set_color("#444")

    # Right: CDF
    ax2 = axes[1]
    ax2.set_facecolor("#111111")

    sorted_d = np.sort(delays)
    cdf = np.arange(1, len(sorted_d)+1) / len(sorted_d)
    ax2.plot(sorted_d, cdf*100, color="#e74c3c", lw=2.5)
    ax2.fill_between(sorted_d, 0, cdf*100, alpha=0.15, color="#e74c3c")

    for d, label in [(3,"3 laps"),(5,"5 laps"),(10,"10 laps")]:
        pct = (delays <= d).mean() * 100
        ax2.axvline(d, color="#555", lw=1, linestyle=":")
        ax2.axhline(pct, color="#555", lw=1, linestyle=":")
        ax2.annotate(f"{pct:.0f}% within\n{label}",
                     xy=(d, pct),
                     xytext=(d+0.5, max(pct-12, 5)),
                     color="white", fontsize=8,
                     arrowprops=dict(arrowstyle="->",
                                     color="#aaa", lw=1))

    ax2.set_xlabel("Laps after STRIDE flag", color="white", fontsize=11)
    ax2.set_ylabel("Cumulative % of stints", color="white", fontsize=11)
    ax2.set_title("Cumulative Response Rate\nto STRIDE Signal",
                  color="white", fontsize=11, fontweight="bold")
    ax2.tick_params(colors="white")
    ax2.set_ylim(0, 105)
    ax2.set_xlim(-0.5, max_d + 0.5)
    for spine in ["top","right"]:
        ax2.spines[spine].set_visible(False)
    for spine in ["bottom","left"]:
        ax2.spines[spine].set_color("#444")

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "human_bias_figure_v2.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"\nFigure saved: {fig_path}")

    # Save results
    txt_path = os.path.join(OUT_DIR, "human_bias_results_v2.txt")
    with open(txt_path, "w") as f:
        f.write("STRIDE Human Bias Analysis — Late-Stint Flags\n\n")
        f.write(f"Total stints with STRIDE flag: {len(df)}\n")
        f.write(f"Late-stint flags (>=55% through stint): {n}\n")
        f.write(f"Median delay: {median_d:.1f} laps\n")
        f.write(f"Mean delay:   {mean_d:.1f} laps\n")
        f.write(f"Within 3 laps: {pct_3:.1f}%\n")
        f.write(f"Within 5 laps: {pct_5:.1f}%\n\n")
        f.write("=== Paper-Ready ===\n")
        f.write(
            f"Among {n} stints in the 2023 held-out season where STRIDE "
            f"issued a late-stint pit-soon flag (P_pit > 0.5, after at "
            f"least 55% of stint duration), teams responded with a median "
            f"delay of {median_d:.0f} laps (mean {mean_d:.1f} laps). "
            f"{pct_3:.0f}% of teams pitted within 3 laps of STRIDE's "
            f"signal and {pct_5:.0f}% within 5 laps, confirming that "
            f"STRIDE consistently precedes actual team pit decisions by "
            f"a measurable and operationally meaningful window even on "
            f"a fully held-out season.\n"
        )
    print(f"Results saved: {txt_path}")

    print(f"\n=== PAPER-READY ===")
    print(f"N={n} late-stint flags | Median={median_d:.0f} laps | "
          f"Mean={mean_d:.1f} | Within 3={pct_3:.0f}% | Within 5={pct_5:.0f}%")

if __name__ == "__main__":
    main()
