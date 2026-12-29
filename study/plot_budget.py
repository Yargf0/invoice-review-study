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

base=Path(__file__).parent
rows=list(csv.DictReader((base/"budget.csv").open()))
fig,ax=plt.subplots(figsize=(3.42,2.52),layout="constrained")
for m,n,label,mark,ink,line in [
        ("rapid",0,"Уверенность","o",".07","-"),
        ("dual",0,"Баланс сумм","s",".36",(0, (5, 2))),
        ("dual",1000,"Два чтения","^",".07",(0, (5, 2, 1, 2))),
        ("lines",1000,"Два чтения и строки","x",".22",(0, (1, 1.2)))]:
    group=[r for r in rows if r["method"]==m and int(r["secondary_pages"])==n]
    ax.plot([int(r["reviewed_fields"]) for r in group],[int(r["wrong_pages"]) for r in group],
            marker=mark, lw=1.05, markersize=3 if m=="lines" else 4.5,
            markevery=range(1,len(group)), linestyle=line, color=ink, label=label,
            markerfacecolor="white", markeredgewidth=.9, markeredgecolor="black")
# At zero checks, all four rules have the same baseline.
start={int(r["wrong_pages"]) for r in rows if int(r["reviewed_fields"])==0 and r["method"] in {"rapid","lines","dual"}}
assert len(start)==1
ax.plot(0, start.pop(), marker="o", color="black", markersize=3)
ax.set(xlim=(-6,206),ylim=(0,21),xticks=[0,50,100,200],yticks=[0,5,10,15,20])
ax.tick_params(labelsize=8.5)
ax.set_title("Счетов с ошибкой из 1 000",loc="left",fontsize=9)
ax.set_xlabel("Проверено полей",fontsize=9)
ax.grid(axis="y",lw=.4,color=".84")
ax.spines[["top","right"]].set_visible(False)
ax.legend(fontsize=8.25,loc="upper right",frameon=True, facecolor='white', framealpha=1, edgecolor='none', fancybox=False,handlelength=2.3,
          handletextpad=.5,labelspacing=.3, borderaxespad=0, borderpad=.25)
fig.savefig(base.parent/"figures/budget.pdf",metadata={"CreationDate":None})
