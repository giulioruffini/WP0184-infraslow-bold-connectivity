"""Draw the nine comparisons in Figure 5a,b from the paired estimates and 95% intervals."""
import numpy as np
from matplotlib import pyplot as plt
import style as ps

WIDTH = 166
SLATE = "#516877"
ROLE = {"cycle": ps.PLUS, "damped": ps.MINUS}
NAMES = {"fitted": "Fitted", "none": "Off", "high": "Both ≥0.5 Hz"}
SIGNALS = ("rate", "bold")
POS = [0, 1, 2, 4.35, 5.35, 6.35, 7.35, 8.35, 9.35]


def number(v):
    if v>=1.e-3:
        return f"{v:.2g}"
    exponent=int(np.floor(np.log10(v)))
    return f"{v/10.**exponent:.1f}",str(exponent).replace("-","−")


def draw(rows):
    h=85
    fig=plt.figure(figsize=ps.mm(WIDTH,h))
    y0,y1=-1.52,10.06
    bottom,span=14.,61.
    def yh(y):return (bottom+span*(y1-y)/(y1-y0))/h
    def label(x,y,string,col=ps.INK,bold=False,fs=8.):
        fig.text(x/WIDTH,yh(y),string,va="center",ha="left",color=col,
                 fontsize=fs,fontweight="bold" if bold else "regular")
    for start,title,reg in ((-1.10,"Self-sustaining","cycle"),(3.28,"Damped","damped")):
        label(0.,start,title,ROLE[reg],True,8.5)
        label(29.,start,"Noise",SLATE,True)
    for row,y in zip(rows,POS,strict=True):
        label(0.,y,row["model"])
        label(29.,y,NAMES[row["noise"]])
    for j,(sig,title) in enumerate(zip(SIGNALS,("Pyramidal output rate","BOLD"),strict=True)):
        x0=50.+60.*j
        w=37.
        ax=fig.add_axes((x0/WIDTH,bottom/h,w/WIDTH,span/h))
        ps.panel(ax,"ab"[j],title,pad=6.)
        ax.set_yticks([])
        ax.set_xlim(-18.5,.5)
        ax.set_ylim(y1,y0)
        ax.set_xticks([-18,-12,-6,0])
        ax.set_xlabel("Log power ratio (base 10)",fontsize=7.6,labelpad=4.)
        ax.tick_params(axis="x",labelsize=7.5)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x",lw=.4,color=ps.GUIDE)
        ax.set_axisbelow(True)
        ax.axvline(0,color=SLATE,ls="--",lw=.70)
        for row,y in zip(rows,POS,strict=True):
            low,x,high=np.log10(row[sig])
            color=ROLE[row["parent"]]
            ax.plot([x,0],[y,y],color=color,lw=2.25,alpha=.16,solid_capstyle="butt")
            ax.plot([low,high],[y,y],color=color,lw=1.6)
            ax.plot(x,y,"o",mec=color,mew=.65,ms=4.2,mfc=color if row["noise"]=="fitted" else "white")
            word=number(row[sig][1])
            if isinstance(word,tuple):
                label(x0+w+2,y,word[0]+" × 10",fs=7.7)
                label(x0+w+12.65,y-.21,word[1],fs=7.05)
            else:
                label(x0+w+2,y,word,fs=7.7)
        label(x0+w+2,-1.23,"Ratio",SLATE,True,7.7)
    return fig
