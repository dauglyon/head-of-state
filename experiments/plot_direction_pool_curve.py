import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = json.load(open("results/direction_pool_curve.json"))
target = {"news": 0.881, "pubmed": 0.794, "cut": 0.903}           # two readers, sentence-based placing (confirm_fast A)
title = {"news": "News topics (12 streams)", "pubmed": "PubMed sections (40 abstracts)", "cut": "News cut inside sentences (12 streams)"}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), dpi=200)
ink, sec, line = "#1f2328", "#57606a", "#2f6fd6"
for ax, name in zip(axes, ("news", "pubmed", "cut")):
    rows = d[name]; x = [max(r["pool_tokens"], 1) for r in rows]; y = [r["accuracy"] for r in rows]
    ax.plot(x[1:], y[1:], color=line, lw=2, marker="o", ms=5, zorder=3)
    ax.scatter([x[0]], [y[0]], color=line, s=30, zorder=3, marker="s")
    ax.annotate("no placing", (x[0], y[0]), xytext=(4, -12), textcoords="offset points", fontsize=8, color=sec)
    ax.axhline(target[name], color=sec, lw=1, ls="--")
    ax.annotate("two readers, sentence-based", (x[-1], target[name]), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8, color=sec)
    ax.set_xscale("symlog", linthresh=400); ax.set_xlim(-50, 20000)
    ax.set_xticks([0, 1000, 2000, 5000, 10000]); ax.set_xticklabels(["0", "1k", "2k", "5k", "10k"])
    ax.set_title(title[name], fontsize=10, color=ink, loc="left")
    ax.set_xlabel("unlabelled tokens the directions were fitted on", fontsize=8, color=sec)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8, colors=sec); ax.grid(axis="y", color="#e6e8eb", lw=0.6)
axes[0].set_ylabel("token accuracy", fontsize=9, color=sec)
fig.suptitle("One reader, no sentences, no labels: the direction placer improves with unlabelled text, then levels off", fontsize=10.5, color=ink, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig("results/direction_pool_curve.png")
print("saved")
