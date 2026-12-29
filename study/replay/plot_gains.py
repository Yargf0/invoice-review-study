"""Figure 3. Count batches by the decrease in invoices with an error at step 100."""
import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

root = Path(__file__).resolve().parents[2]
with (root / "study" / "queue_batches.csv").open(encoding="utf-8-sig") as src:
    rows = list(csv.DictReader(src))
assert len(rows) == len({row["batch"] for row in rows}) == 48

families = {item.name for item in font_manager.fontManager.ttflist}
serif = next(f for f in ("Times New Roman", "TeX Gyre Termes", "Liberation Serif",
                         "DejaVu Serif") if f in families)
plt.rcParams.update({"pdf.fonttype": 42, "font.family": serif, "font.size": 9,
                     "axes.linewidth": .55})
fig, ax = plt.subplots(figsize=(3.395, 1.94))
fig.subplots_adjust(left=.146, right=.985, bottom=.229, top=.955)
for key, offset, ink, label in [
        ("balance", -.165, ".19", "Только пересчёт"),
        ("dual", .165, "white", "Смена приоритета и пересчёт")]:
    counts = Counter(int(row[key]) - int(row["adaptive"]) for row in rows)
    # A new negative or larger outcome requires extending the axis.
    assert set(counts) <= set(range(4)) and sum(counts.values()) == 48
    bars = ax.bar([i + offset for i in range(4)], [counts[i] for i in range(4)],
                  width=.274, label=label, facecolor=ink, edgecolor=".1", linewidth=.65)
    ax.bar_label(bars, padding=1.5, fontsize=9)
ax.set(xlim=(-.48, 3.48), ylim=(0, 34), xticks=range(4), yticks=(0, 10, 20, 30))
ax.set_ylabel("Число партий", labelpad=3)
ax.set_xlabel("Дополнительно исправлено счетов в партии", labelpad=2)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(axis="x", length=0, pad=2)
ax.tick_params(axis="y", length=2, width=.55, pad=2)
ax.legend(loc="upper right", frameon=False, handlelength=1, handletextpad=.48,
          borderaxespad=.12, borderpad=.1, labelspacing=.56, fontsize=8.75)
fig.savefig(root / "figures" / "gains.pdf", metadata={"CreationDate": None})
