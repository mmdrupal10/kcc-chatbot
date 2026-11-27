# Make the three charts for the slides and report (16:9 PNGs).
# All numbers come from the graded results files (gold-URL space fix applied).
import matplotlib
matplotlib.use("Agg")                      # draw to files, no window
import matplotlib.pyplot as plt

# Reference palette (light mode): categorical slots in fixed order + text/grid tokens
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})

def title(ax, main, sub):
    """Bold title with a one-line takeaway under it."""
    ax.set_title(main, loc="left", fontsize=16, fontweight="bold", pad=34)
    ax.text(0, 1.04, sub, transform=ax.transAxes, fontsize=11.5, color=INK2)

# ---------------------------------------------------------------- 1. The journey
versions = ["No RAG", "Basic RAG\n(baseline)", "+ Hybrid search,\n100-word chunks",
            "+ Detailed prompt\n(rejected)", "+ 3B model\n(final)"]
correct = [0.175, 0.699, 0.734, 0.755, 0.804]   # correctness, answerable questions
halluc  = [0.424, 0.128, 0.158, 0.281, 0.099]   # hallucination, all questions

fig, ax = plt.subplots(figsize=(10, 5.6))
x = range(len(versions)); w = 0.36
b1 = ax.bar([i - w/2 - 0.01 for i in x], correct, w, color=BLUE, label="Correct answers (answerable questions)")
b2 = ax.bar([i + w/2 + 0.01 for i in x], halluc, w, color=ORANGE, label="Hallucination rate (all questions)")
for bars in (b1, b2):                            # value on each bar: only 10 bars, so it stays readable
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.015, f"{b.get_height():.0%}",
                ha="center", fontsize=10.5, color=INK)
ax.set_xticks(list(x)); ax.set_xticklabels(versions, fontsize=10.5)
ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.legend(loc="upper left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=2, fontsize=10.5)
title(ax, "From no RAG to the final chatbot",
      "Correct answers rose from 18% to 80%; hallucinations fell from 42% to 10%")
fig.tight_layout(); fig.savefig("chart1_journey.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- 2. Retrieval
labels = ["Baseline\nembeddings, 200 words, k=4", "Hybrid search\n100 words, k=8",
          "Hybrid on full-site crawl\n(no duplicate pages)"]
acc = [0.713, 0.909, 0.930]
fig, ax = plt.subplots(figsize=(10, 5.6))
bars = ax.bar(labels, acc, 0.5, color=BLUE)
for b in bars:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.015, f"{b.get_height():.1%}",
            ha="center", fontsize=12, color=INK)
ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.set_ylabel("Right page found (143 answerable questions)")
title(ax, "Better search finds the right page more often",
      "Hybrid search (embeddings + BM25) with smaller chunks: 71% to 93%")
fig.tight_layout(); fig.savefig("chart2_retrieval.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- 3. Remaining errors, by cause
groups = ["Calendar questions (18)", "All other questions (125)"]
ok       = [4, 111]         # correct
misread  = [13, 10]         # wrong although the right page was retrieved (reading error)
notfound = [1, 4]           # the right page was not retrieved (search error)
totals = [18, 125]
fig, ax = plt.subplots(figsize=(10, 4.2))
y = [1, 0]                                     # calendar on top
left = [0, 0]
for vals, color, name in [(ok, BLUE, "Correct"), (misread, ORANGE, "Wrong, though the right page was found"),
                          (notfound, AQUA, "Wrong, right page not found")]:
    shares = [v / t for v, t in zip(vals, totals)]
    ax.barh(y, shares, 0.55, left=left, color=color, label=name,
            edgecolor=SURFACE, linewidth=2)    # 2px surface gap between segments
    for yi, l, s_, v in zip(y, left, shares, vals):
        if s_ >= 0.025:                        # label every segment wide enough to hold a number
            ax.text(l + s_/2, yi, f"{v}", ha="center", va="center", color="white", fontsize=11, fontweight="bold")
    left = [l + s_ for l, s_ in zip(left, shares)]
ax.set_yticks(y); ax.set_yticklabels(groups, fontsize=11.5)
ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.tick_params(length=0); ax.spines["left"].set_visible(False)
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.14), frameon=False, ncol=3, fontsize=10.5)
title(ax, "Where the final chatbot still goes wrong",
      "Calendar: 13% of questions, half the errors. 23 of 28 errors: page found, then misread.")
fig.tight_layout(); fig.savefig("chart3_errors.png", dpi=200); plt.close(fig)
print("saved 3 charts")
