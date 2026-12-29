from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

families = {item.name for item in font_manager.fontManager.ttflist}
serif = next(f for f in ("Times New Roman", "TeX Gyre Termes", "Liberation Serif",
                         "DejaVu Serif") if f in families)
plt.rcParams.update({"pdf.fonttype": 42, "font.family": serif, "font.size": 9,
                     "axes.linewidth": .55, "axes.axisbelow": True})

root=Path(__file__).resolve().parent
with (root/"results/curve.csv").open() as f:
    rows=list(csv.DictReader(f))
x,y,z,q=([float(r[k]) for r in rows] for k in ("positions","rank_left","random_mean_left","matched_mean_left"))

fig,ax=plt.subplots(figsize=(3.45,2.52),layout="constrained")
ax.set(xlim=(135,602),ylim=(-0.6,20.5),xticks=[144,240,338,430,515,592],yticks=[0,5,10,15,20],
       xlabel="Число проверенных полей")
ax.set_title("Страниц с ошибкой из 74",loc="left",fontsize=9)
ax.spines[["top","right"]].set_visible(False)
ax.grid(axis="y",color=".84",linewidth=.4)
ax.plot(x,z,color=".25",ls=(0, (5, 2)),lw=1.05,label="По числу отметок")
ax.plot(x,q,color=".38",ls=(0, (1, 1.15)),lw=1.35,label="По отметкам и качеству")
ax.step(x,y,where="post",color="black",lw=1,label="По уверенности OCR")
ax.plot([338,338],[5,z[37]],color="black",lw=.6)
for value,label,color,dy in [(5,"5","black",-12),(z[37],"8,4",".15",5)]:
    ax.plot(338,value,"o",ms=3,color=color)
    ax.annotate(label,(338,value),xytext=(3,dy),textcoords="offset points",color=color)
ax.legend(frameon=True, facecolor='white', framealpha=1, edgecolor='none', fancybox=False,loc="upper right",fontsize=8.5,borderaxespad=.08,handlelength=2.1,handletextpad=.5)
fig.savefig(root/"figures/curve.pdf",metadata={"CreationDate":None})
