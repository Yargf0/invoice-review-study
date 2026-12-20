from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
with (root/"results/curve.csv").open() as f:
    rows=list(csv.DictReader(f))
x,y,z,q=([float(r[k]) for r in rows] for k in ("positions","rank_left","random_mean_left","matched_mean_left"))
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42})
fig,ax=plt.subplots(figsize=(3.45,2.52),layout="constrained")
ax.set(xlim=(135,602),ylim=(-0.6,20.5),xticks=[144,240,338,430,515,592],yticks=[0,5,10,15,20],
       xlabel="Число проверенных полей")
ax.set_title("Страниц с ошибкой из 74",loc="left",fontsize=8)
ax.spines[["top","right"]].set_visible(False)
ax.grid(axis="y",color="#dddddd",linewidth=.45)
ax.plot(x,z,color="#984700",ls="--",lw=1.3,label="По числу отметок")
ax.plot(x,q,color="#963e70",ls=":",lw=1.5,label="По отметкам и качеству")
ax.step(x,y,where="post",color="#005977",lw=1.3,label="По уверенности OCR")
ax.plot([338,338],[5,z[37]],color="black",lw=.6)
for value,label,color,dy in [(5,"5","#005977",-10),(z[37],"8,4","#984700",5)]:
    ax.plot(338,value,"o",ms=3,color=color)
    ax.annotate(label,(338,value),xytext=(3,dy),textcoords="offset points",color=color)
ax.legend(frameon=False,loc="upper right",fontsize=7,borderaxespad=.12)
fig.savefig(root/"figures/curve.pdf",metadata={"CreationDate":None})
