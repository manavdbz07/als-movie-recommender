"""Regenerate all README figures using only the published summary tables."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
import pandas as pd
import numpy as np

OUT = Path(__file__).parent
ink, muted, green, red, gold = "#112e39","#43616a","#007568","#be4828","#f7b657"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"text.color":ink,
    "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
    "axes.edgecolor":"#b2c6c6","axes.labelcolor":muted,"xtick.color":muted,
    "ytick.color":muted,"legend.frameon":False,"axes.titleweight":"bold",
    "axes.titlecolor":ink,"axes.titlelocation":"left"})


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def save(fig,name):
    fig.savefig(OUT/(name+".png"),dpi=165,facecolor=fig.get_facecolor())
    plt.close(fig)


def pair(title,subtitle):
    fig,axes=plt.subplots(1,2,figsize=(12,5.25))
    fig.subplots_adjust(left=.08,right=.972,top=.69,bottom=.15,wspace=.30)
    fig.text(.043,.89,title,weight="bold",fontsize=18)
    fig.text(.043,.817,subtitle,fontsize=11,color=muted)
    for ax in axes:
        ax.grid(axis="y",color="#e0ebeb",lw=.8)
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
    return fig,axes


metrics=read("accuracy")
wide=metrics.pivot(index="group",columns="model",values="rmse")
folds=wide.loc[[f"u{i}" for i in range(1,6)]]
fig=plt.figure(figsize=(12,4.3),facecolor=ink)
lime="#92edd4"
white="#f2f8f7"
fig.text(.05,.855,"MOVIELENS 100K    /    FIVE-FOLD EVALUATION",fontsize=11,weight="bold",color=lime)
fig.text(.05,.58,f"{folds.gd.mean():.5f}",fontsize=54,weight="bold",color=white)
fig.text(.052,.48,"Mean validation RMSE",fontsize=15,color=white)
fig.text(.052,.302,"7 factors   /   λ = 0.12",color=lime,fontsize=14,weight="bold")
fig.text(.052,.18,"100,000 held-out predictions",color=white,fontsize=11)
ax=fig.add_axes([.45,.19,.485,.62],facecolor=ink)
ax.set_xlim(.895,1.06)
ax.set_ylim(-.55,4.55)
for j, row in enumerate(folds.itertuples()):
    y=4-j
    ax.plot([row.gd,row.film_mean],[y,y],color="#52737d",lw=2)
    for value,col,side in [(row.gd,lime,-1),(row.film_mean,gold,1)]:
        ax.scatter(value,y,color=col,s=70,zorder=5)
        ax.text(value+side*.004,y,f"{value:.4f}",ha="right" if side<0 else "left",
                va="center",fontsize=10,color=white)
    ax.text((row.gd+row.film_mean)/2,y+.105,f"Fold {j+1}",ha="center",color="#c3d6dc",fontsize=9)
ax.axis("off")
fig.text(.469,.855,"●   Gradient descent",color=lime,weight="bold")
fig.text(.775,.855,"●   Film mean",color=gold,weight="bold")
fig.text(.677,.088,"←   Lower RMSE is better",ha="center",color=white)
save(fig,"folds")

grid=read("grid")
best=grid.loc[grid.groupby("d").mean_rmse.idxmin()]
tail=read("tail").groupby("lambda").rmse.mean()
curve=pd.concat([grid[grid.d==7].set_index("lambda").mean_rmse,tail]).sort_index()
fig,(a,b)=pair("Seven factors win by a narrow margin",
               "Left: tuning the penalty changes the ranking.   Right: the minimum at seven factors is shallow.")
for ax,values,ticks,title,xlabel in [
        (a,best.mean_rmse.to_numpy(),best.d,"Mean fold RMSE by dimension","Latent factors"),
        (b,curve.values,[f"{v:g}".lstrip("0") for v in curve.index],"Mean fold RMSE at d = 7","Regularisation λ")]:
    x=np.arange(len(values))
    ax.plot(x,values,"o-",color=green,lw=2.4,ms=5)
    ax.set_xticks(x,ticks,fontsize=9)
    ax.set_xlabel(xlabel+"  ·  tested settings",labelpad=8)
    ax.set_title(title,pad=12)
    idx=values.argmin()
    ax.scatter(idx,values[idx],color=red,s=75,zorder=4)
    ax.annotate(f"{values[idx]:.5f}",xy=(idx,values[idx]),xytext=(.47,.56),
                textcoords="axes fraction",color=red,weight="bold",
                arrowprops=dict(arrowstyle="->",color=red))
    ax.margins(y=.12,x=.04)
    if ax is a:
        same = grid[grid["lambda"]==.125].sort_values("d")
        assert list(same.d)==list(best.d)
        a.plot(x,same.mean_rmse,"o--",color=muted,ms=3,lw=1.2)
        a.legend(["Tuned λ","Minimum","λ = 0.125"],loc="upper right",fontsize=8,ncol=3)
save(fig,"tuning")

fig,(a,b)=pair("A film’s rating history changes the result",
               "Counts come from each training fold. The right panel holds λ at 0.12 on the separate u1 validation split.")
bins=["0-0","1-1","2-9","10-49","50-99","100-9999"]
for name,color,label in [("gd",green,"Gradient descent"),("film_mean",red,"Film mean")]:
    a.plot(np.arange(6),wide.loc[bins,name],"o-",lw=2.2,color=color,label=label)
a.set_xticks(range(6),["0","1","2–9","10–49","50–99","100+"])
a.set_title("Pooled RMSE by film history",pad=11)
a.set_xlabel("Training ratings for the film",labelpad=9)
a.legend(loc="upper right")
films=read("films2").merge(read("films7"),on=["movie_id","training","validation"],suffixes=("_2","_7"))
sample=films[films.validation>=20]
low,high=.38,1.65
b.plot([low,high],[low,high],"--",color="#809b9f",lw=1)
for improved,color,label in [(True,green,"7 wins"),(False,red,"2 wins")]:
    s=sample[(sample.rmse_7<sample.rmse_2)==improved]
    b.scatter(s.rmse_2,s.rmse_7,s=17,alpha=.68,color=color,label=f"{label} · {len(s)}")
b.set(xlim=(low,high),ylim=(low,high),xlabel="RMSE at d = 2",ylabel="RMSE at d = 7")
b.set_title("One point per film · ≥20 validation ratings",pad=11)
b.legend(loc="upper left",fontsize=9)
for movie,offset in [(240,(6,-9)),(1012,(-42,8))]:
    row=sample[sample.movie_id==movie].iloc[0]
    b.annotate(f"#{movie}",(row.rmse_2,row.rmse_7),xytext=offset,textcoords="offset points",fontsize=9,weight="bold")
save(fig,"history")

fig,(a,b)=pair("How much work does one sweep buy?",
               "The toy experiment records both half-sweeps. The timed comparison uses all 80,000 training ratings in u1.base.")
toy=read("toy")
trace=read("trace")
for label,color,style in [("GD",green,"-"),("Exact",red,"--")]:
    a.plot(toy.sweep,toy[label.lower()],style,marker=".",color=color,label=label,lw=2)
    sample=trace[(trace.method==label)&(trace["repeat"]==1)&(trace.sweep>0)]
    b.plot(sample.sweep,sample.loss/1000,style,color=color,lw=2,label=label)
    b.scatter(sample.sweep.iloc[-1],sample.loss.iloc[-1]/1000,s=55,color=color,zorder=4)
a.set_title("Six ratings · objective by half-sweep",pad=12)
a.set_xlabel("Sweep")
a.legend()
b.set_title("Fold 1 · training objective in thousands",pad=12)
b.set_xlabel("Full sweep, starting at 1")
for x,tx,label,col in [(55,33,"Exact · 55",red),(176,115,"GD · 176",green)]:
    b.annotate(label,(x,127.25),xytext=(tx,134),color=col,weight="bold",arrowprops=dict(arrowstyle="->",color=col))
save(fig,"solvers")

fig,(a,b)=pair("Most predictions land near the middle",
               "Each row on the left sums to 100% before rounding. The right panel compares the predicted mean with each actual score.")
counts=read("rounded").set_index("rating")
share=counts.div(counts.sum(axis=1),axis=0)*100
a.grid(False)
a.imshow(share,aspect="auto",cmap=LinearSegmentedColormap.from_list("custom",["#f2f7f6","#6fc5ae","#00594e"]),vmin=0,vmax=70)
for j in range(5):
    for i in range(5):
        val=share.iloc[j,i]
        a.text(i,j,f"{val:.1f}%",va="center",ha="center",color="white" if val>43 else ink,weight="bold" if i==j else "normal")
a.set_xticks(range(5),range(1,6))
a.set_yticks(range(5),range(1,6))
a.set(xlabel="Predicted stars (rounded)",ylabel="Actual stars")
a.set_title("Where each actual rating lands",pad=12)
cal=read("calibration")
b.plot([1,5],[1,5],"--",color="#78909a",label="Exact agreement")
b.plot(cal.rating,cal.mean_prediction,"o-",color=green,lw=2.5,label="Mean prediction")
for x,y in zip(cal.rating,cal.mean_prediction):
    b.text(x,y+.17,f"{y:.2f}",color=green,ha="center",weight="bold")
b.set_xticks(range(1,6))
b.set_yticks(range(1,6))
b.set(xlabel="Actual stars",ylabel="Mean predicted stars",xlim=(.8,5.2),ylim=(.8,5.2))
b.set_title("Average prediction before rounding",pad=12)
b.legend(loc="lower right",fontsize=9)
save(fig,"ratings")


fig,(a,b)=pair("Faster sweeps, longer training",
               "Fold 1 · median of three serial runs on the same machine. Dots mark individual runs.")
timing=read("timing")
for ax,key,title,unit in [(a,"seconds","One sweep, averaged over a run","ms"),(b,"seconds","Time to the stopping threshold","s")]:
    for j,(name,color) in enumerate([("Exact",red),("GD",green)]):
        part=timing[timing.method==name]
        vals=part.seconds if ax is b else part.seconds/part.sweeps*1000
        center=vals.median()
        ax.barh(j,center,height=.42,color=color,alpha=.9)
        ax.scatter(vals,[j-.09,j,j+.09],s=25,color=ink,edgecolor="white",zorder=3)
        ax.text(center*1.05+.01,j,f"{center:.2f} {unit}",va="center",weight="bold")
    ax.set_yticks([0,1],["Exact","GD"])
    ax.set_xlim(0,155 if ax is a else 21)
    ax.set_ylim(-.6,1.6)
    ax.set_title(title,pad=12)
    ax.grid(False)
    ax.grid(axis="x",color="#e0ebeb")
    ax.set_xlabel("Milliseconds per sweep" if ax is a else "Seconds per fit")
save(fig,"timing")
