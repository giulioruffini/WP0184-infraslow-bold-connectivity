"""Compact Figure 2 at 150 x 62 mm, preserving the original data and colors.

Only layout, type size, and marker size differ from plot_paper_20261023.generation.
The other article figures are untouched. No trajectories are generated.
"""
from plot_paper_compact import (
    Path, json, plt, Line2D, NullFormatter, ROOT, OUT, ps,
    INK, PLUS, MINUS, SOURCES, DATA, CHECKS,
    digest, source, js, save, panel, points,
)

def generation():
    dat=js("notes/2026-10-23_klaus_paperfig/figure2_sources.json");rows=dat["rows"]
    for item in dat["sources"]["reports"].values():
        assert digest(source(item["path"]))==item["sha256"]
    for cid,item in dat["sources"]["records"].items():
        p=Path(item["result"]).parent.parent/"records"/(cid+".npz")
        assert digest(source(p))==item["npz_sha256"]
    fig,axes=ps.subplots(1,3,150,62)
    ax=axes[0]
    for x,arm in enumerate(("native","hpass","lpass","isolated")):
        vals=[r["value"] for r in rows if r["panel"]=="A" and
              ((r["group"]=="complementary" and r["arm"]==arm and r["units"]=="rate^2") or
               (arm=="isolated" and r["group"]=="isolation"))]
        points(ax,x,vals,PLUS if arm!="isolated" else "#AA7B91",hollow=arm=="isolated",width=.07)
    refs=[r["value"] for r in rows if r["panel"]=="A" and r["group"]=="isolation block reference"]
    points(ax,.20,refs,"#A7B0B5","s",hollow=True,width=.02)
    ax.text(2.9,1e-22,"Numerical\nresidual",ha="center",fontsize=7.5,color="#8E6277")
    ax.set(yscale="log",ylim=(1e-30,1e-5),xlim=(-.5,3.5),ylabel="Receiver ISO power (rate²)")
    ax.set_yticks([1e-28,1e-21,1e-14,1e-7]);ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(range(4),["Native","High-\npass","Low-\npass","Isolated"])
    panel(ax,"a","Receiver ISO")
    ax=axes[1];contrast_rows=[]
    for x,(group,ref,test) in enumerate((("natc","native","nnotch"),("beat","lallp","lnotch"))):
        for dx,key,color,mark in ((-.13,"incoming",MINUS,"s"),(.13,"receiver",PLUS,"o")):
            values=[]
            for ic in (1401,1402):
                for w in (1,2):
                    match=lambda arm:next(r["value"] for r in rows if r["panel"]=="B" and r["group"]==group and r["arm"]==arm and r["ic"]==ic and r["window"]==w and r["quantity"].startswith(key))
                    ratio=match(test)/match(ref);values.append(ratio)
                    contrast_rows.append(dict(group=group,signal=key,ic=ic,window=w,ratio=ratio))
            points(ax,x+dx,values,color,mark,width=.035)
    ax.set(yscale="log",ylim=(1e-7,2),xlim=(-.5,1.5),ylabel="Power / corresponding reference")
    ax.set_yticks([1e-6,1e-4,1e-2,1]);ax.yaxis.set_minor_formatter(NullFormatter());ax.axhline(1,color="#C6CDD1",lw=.8)
    ax.set_xticks([0,1],["Native\nnotch","Low-pass\nnotch"]);panel(ax,"b","Carrier rejection")
    ax=axes[2]
    for x,(group,arm) in enumerate((("natc","native"),("natc","nnotch"),("beat","lallp"),("beat","lnotch"))):
        for j,ic in enumerate((1401,1402)):
            q1,md,q3=next(r["value"] for r in rows if r["panel"]=="C" and r["group"]==group and r["arm"]==arm and r["ic"]==ic)
            xx=x+(j-.5)*.16;cc=PLUS if group=="natc" else "#248479"
            ax.plot([xx,xx],[q1,q3],color=cc,lw=1)
            ax.scatter(xx,md,s=14,marker="o" if j==0 else "s",color=cc,zorder=3)
    ax.axvline(1.5,color="#C6CDD1",lw=.8)
    ax.set(ylim=(0,1.05),xlim=(-.5,3.5),ylabel="Held-out prediction score",yticks=[0,.25,.5,.75,1])
    ax.set_xticks(range(4),["Native","Notch","LP\ncontrol","LP\nnotch"])
    panel(ax,"c","Beat prediction")
    fig.legend(handles=[Line2D([],[],marker="s",ls="",color=MINUS,label="b: incoming gamma"),Line2D([],[],marker="o",ls="",color=PLUS,label="b: receiver ISO"),Line2D([],[],marker="o",ls="",color=INK,label="c: IC 1401"),Line2D([],[],marker="s",ls="",color=INK,label="c: IC 1402")],ncol=4,loc="outside lower center",frameon=False)
    DATA["fig2_generation"]=dict(table=rows,ratios=contrast_rows)
    save(fig,"fig2_generation_and_beating")


if __name__ == "__main__":
    for path in ("manuscript/code/ping/plot_paper_generation.py",
                 "manuscript/code/ping/paper_style.py",
                 "manuscript/code/ping/plot_paper_20261023.py"):
        source(path)
    generation()
    old = json.loads((ROOT / "manuscript/figures/20261023/main_figure_data.json").read_text())
    assert DATA["fig2_generation"] == old["fig2_generation"]
    for name, obj in (("generation_data", DATA["fig2_generation"]),
                      ("generation_sources", SOURCES), ("generation_checks", CHECKS)):
        (OUT / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n")
    print("Figure 2 data exactly equal to the preceding figure; other assets untouched.")
