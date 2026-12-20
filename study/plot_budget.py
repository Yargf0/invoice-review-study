from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["pdf.fonttype"]=42

base=Path(__file__).parent
rows=list(csv.DictReader((base/"budget.csv").open()))
fig,ax=plt.subplots(figsize=(3.42,2.52),layout="constrained")
for m,n,label,mark,color in [
        ("rapid",0,"Уверенность","o","#4a6573"),
        ("dual",0,"Баланс сумм","s","#b76321"),
        ("dual",1000,"Два чтения","^","#0f6c64"),
        ("lines",1000,"Два чтения и строки","x","#6e4282")]:
    group=[r for r in rows if r["method"]==m and int(r["secondary_pages"])==n]
    ax.plot([int(r["reviewed_fields"]) for r in group],[int(r["wrong_pages"]) for r in group],
            marker=mark,lw=1.15,markersize=4,linestyle="--" if m=="lines" else "-",color=color,label=label)
ax.set(xlim=(-6,206),ylim=(0,21),xticks=[0,50,100,200],yticks=[0,5,10,15,20])
ax.tick_params(labelsize=8)
ax.set_title("Счетов с ошибкой из 1 000",loc="left",fontsize=9)
ax.set_xlabel("Проверено полей",fontsize=8)
ax.grid(axis="y",lw=.4,color="#bccbd2")
ax.spines[["top","right"]].set_visible(False)
ax.legend(fontsize=6.9,loc="upper right",frameon=False)
fig.savefig(base.parent/"figures/budget.pdf",metadata={"CreationDate":None})
