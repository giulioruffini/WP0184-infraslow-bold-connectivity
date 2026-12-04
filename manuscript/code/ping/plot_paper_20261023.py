"""Current main figures from frozen October 21–23 evidence; no integrations.

Figure 2 uses Klaus's independently assembled generation/beating source table.
All figures are 180 mm wide. Numeric rows and every source hash are retained.
"""
from pathlib import Path
import hashlib
import json
import sys
import os
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/tn0486-mpl-paper")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import NullFormatter

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "manuscript/figures/20261023"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path.home() / ".agents/skills/figcheck/scripts"))
import overlap
import r1_stage3 as s3

WIDTH = 180 / 25.4
INK = "#253844"
PLUS, MINUS = "#B45926", "#227AA1"
RATE, BOLD = "#758792", "#182F40"
SOURCE_COLORS = ["#247E81", "#C27B32", "#527DA5", "#9B658F"]
SOURCES, DATA, CHECKS = {}, {}, {}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.labelsize": 9, "axes.titlesize": 9.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8.5, "pdf.fonttype": 42,
                     "svg.fonttype": "none", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#75828A",
                     "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK,
                     "savefig.dpi": 220})


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(path):
    path = ROOT / path
    SOURCES[str(path.relative_to(ROOT))] = digest(path)
    return path


def js(path):
    return json.loads(source(path).read_text())


def archive(path, pin):
    p = source(path)
    assert digest(p) == pin, str(p)
    with np.load(p) as a:
        return {k: a[k] for k in ("coef", "power", "flag", "bold_component_coef") if k in a}


def save(fig, name):
    fig.canvas.draw()
    issues = overlap.check(fig, name=name, placed_frac=1, min_pt=8,
                           textwidth_in=WIDTH, check_clipping=True)
    CHECKS[name] = dict(findings=issues, width_mm=180, height_mm=fig.get_figheight()*25.4)
    fig.savefig(OUT / (name + ".pdf"))
    fig.savefig(OUT / (name + ".png"))
    plt.close(fig)


def panel(ax, letter, title=None):
    ax.set_title(letter, loc="left", weight="bold", pad=10)
    if title:
        ax.set_title(title, loc="center", pad=10)


def points(ax, x, values, color, marker="o", hollow=False, width=.10):
    values = np.asarray(values, float)
    ax.plot([x, x], [values.min(), values.max()], color=color, lw=1.0, zorder=2)
    ax.plot([x-.07, x+.07], [np.median(values)]*2, color=color, lw=2, zorder=3)
    ax.scatter(x + np.linspace(-width, width, len(values)), values, marker=marker,
               s=24, edgecolor=color, facecolor="white" if hollow else color,
               lw=.8, zorder=4)


W = np.asarray(s3.setup()["net"]["W"])
IX = np.triu_indices(82, 1)
DATA["provenance"] = dict(
    sc_sha256=hashlib.sha256(np.ascontiguousarray(W).tobytes()).hexdigest(),
    sc_dtype=str(W.dtype), sc_shape=list(W.shape), sc_matrix=W.tolist(),
    edge_count=len(IX[0]), generator_sha256=digest(Path(__file__)))
source("manuscript/code/ping/plot_paper_20261023.py")


def cov(a):
    return a.real @ a.real.T + a.imag @ a.imag.T


def fc(a):
    K = cov(a)
    d = np.diag(K)
    assert np.all(np.isfinite(d)) and np.all(d > 0)
    return K / np.sqrt(np.outer(d, d))


def corr(a, b):
    a, b = a-a.mean(), b-b.mean()
    return float(a@b/np.sqrt((a@a)*(b@b)))


def load_ping(branch, arm, realization, block=None):
    if branch == "plus":
        block = block or "comp"
        prefix = "q2c" if block == "comp" else "q2n"
        cid = f"s3b_{prefix}{arm}_a1_b-1.5_ell0.45_ic{realization}_dt0.25ms"
    else:
        block = "noisyf"
        cid = f"s3b_q2m{arm}_a1_b0.5_ell0.6_c100_seed{realization}_dt0.25ms"
    base = f"notes/2026-10-22_klaus_{block}"
    result = js(f"{base}/results/{cid}.json")
    return archive(f"{base}/records/{cid}.npz", result["npz_sha256"])


def schematic():
    fig = plt.figure(figsize=(WIDTH, 6.9), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.05, 1.15])
    a = fig.add_subplot(gs[0, :]); a.set_axis_off(); a.set_xticks([]); a.set_yticks([]); a.set_xlim(0, 1); a.set_ylim(0, 1)
    panel(a, "a", "Neural transmission and BOLD observation")
    def box(x, y, w, h, text, color):
        a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.01,rounding_size=0.02",
                                  facecolor=color,edgecolor="#9CAAB2",lw=.8))
        a.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=9)
    box(.02,.55,.23,.26,"Sender parcels\nfiring rates $r_j$", "#E5F1F0")
    box(.35,.55,.28,.26,"Filtered deviations $y_j$\n$C=G W y$", "#EDF0F7")
    box(.74,.55,.24,.26,"Receiver PING\nsigmoid rate $r_i$", "#F8ECE4")
    box(.30,.03,.47,.29,"Synaptic BOLD drive\n$X_i=270r_i+p_i+C_i+\\xi_i$", "#EDF3F6")
    for start,end in [((.25,.68),(.35,.68)),((.63,.68),(.74,.68)),((.86,.55),(.69,.32)),((.49,.55),(.49,.32))]:
        a.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=11,lw=1.1,color=INK))
    a.text(.88,.18,"Linear\nhemodynamics",ha="center",va="center",fontsize=8.5)
    a.add_patch(FancyArrowPatch((.77,.18),(.80,.18),arrowstyle="-|>",mutation_scale=11,color=INK))
    a.text(.02,.15,"$\\xi=0$: $\\mathrm{PING}^{+}$\n$\\xi\\ne0$: $\\mathrm{PING}^{-}$",fontsize=9,va="center")
    b = fig.add_subplot(gs[1,:]); b.set_axis_off(); b.set_xticks([]); b.set_yticks([]); panel(b,"b","Removal and diagnostic restoration of quadratic mixing")
    b.text(.01,.80,r"PING: $r=\sigma(v_*+\delta v)=\sigma_*+\sigma'_*\delta v+\frac{1}{2}\sigma''_*(\delta v)^2+\cdots$",fontsize=10)
    b.text(.01,.50,r"SL primary: $\dot z_i=\lambda_i z_i+c_i|z_i|^2z_i+$ coupling and input;  $r_1=r_*+2\,\mathrm{Re}(g_1z)$",fontsize=9)
    b.text(.01,.19,r"Add-back: $r_2=r_1+s_{11}|z|^2+\mathrm{Re}(g_{20}z^2)$; a separate observation on the same trajectory.",fontsize=9)
    c = fig.add_subplot(gs[2,0]); panel(c,"c","Transmission filters")
    f = np.logspace(-3,2.3,1200); L=(1+1j*f/5)**-4
    c.semilogx(f,abs(L)**2,color=PLUS,lw=1.7,label="Low-pass")
    c.semilogx(f,abs(1-L)**2,color=MINUS,lw=1.7,label="High-pass")
    c.axvspan(.01,.1,color="#D8EAF1",alpha=.7); c.axvspan(25,60,color="#F7E8D4",alpha=.7)
    c.set(xlabel="Frequency (Hz)",ylabel="Transmission power gain",xlim=(.001,200),ylim=(0,2.1))
    c.legend(frameon=False,loc="upper left"); c.set_yticks([0,1,2]); c.set_xticks([.001,.01,.1,1,10,100]); c.xaxis.set_minor_formatter(NullFormatter())
    d=fig.add_subplot(gs[2,1]);d.set_axis_off();d.set_xticks([]);d.set_yticks([]);panel(d,"d","Selected operating points")
    d.text(.02,.79,"$\\mathrm{PING}^{+}$  •  no noise",color=PLUS,weight="bold",fontsize=10)
    d.text(.02,.60,"Above local Hopf; sustained gamma\n$G=324.01$, $\\beta/\\beta_H=-1.5$",linespacing=1.5)
    d.text(.02,.30,"$\\mathrm{PING}^{-}$  •  noise-driven",color=MINUS,weight="bold",fontsize=10)
    d.text(.02,.10,"Below local Hopf\n$G=427.93$, $\\beta/\\beta_H=+0.5$",linespacing=1.5)
    save(fig,"fig1_model_and_contrast")


def transmission():
    empirical = js("notes/2026-10-23_kaiti_synthesis/empirical_filter_scores.json")
    fig, axes = plt.subplots(2,3,figsize=(WIDTH,5.5),layout="constrained")
    rows=[]
    for bi,(branch,ids,color) in enumerate((("plus",(1401,1402),PLUS),("minus",(4101,4102),MINUS))):
        natives={r:load_ping(branch,"native",r) for r in ids}
        for arm_i,arm in enumerate(("native","hpass","lpass")):
            arows=[]
            for r in ids:
                a=load_ping(branch,arm,r); n=natives[r]
                for w in (0,1):
                    row=dict(branch=branch,arm=arm,realization=r,window=w+1,
                        rate_power_ratio=float(np.median(a["power"][0,w,0]/n["power"][0,w,0])),
                        bold_power_ratio=float(np.median(a["power"][2,w,0]/n["power"][2,w,0])),
                        r_sc=corr(fc(a["coef"][2,w,0])[IX],W[IX]))
                    arows.append(row);rows.append(row)
            for offset,signal,cc,mark in ((-.15,"rate_power_ratio",RATE,"s"),(.15,"bold_power_ratio",BOLD,"o")):
                points(axes[bi,0],arm_i+offset,[r[signal] for r in arows],cc,mark,width=.045)
            points(axes[bi,1],arm_i,[r["r_sc"] for r in arows],color,width=.09)
            e=empirical["ensembles"][branch+"_"+arm]["windows"]
            points(axes[bi,2],arm_i,[v["pearson"] for v in e.values()],color,width=.045)
        axes[bi,0].set_yscale("log");axes[bi,0].set_ylim((1e-6,2) if bi==0 else (.8,1.12))
        if bi==0: axes[bi,0].set_yticks([1e-6,1e-4,1e-2,1])
        else:
            axes[bi,0].set_yticks([.8,.9,1,1.1]);axes[bi,0].set_yticklabels(["0.8","0.9","1.0","1.1"])
        axes[bi,0].yaxis.set_minor_formatter(NullFormatter())
        axes[bi,0].set_ylabel(("$\\mathrm{PING}^{+}$ (no noise)" if bi==0 else "$\\mathrm{PING}^{-}$ (noisy)")+"\nPower / native")
        axes[bi,1].set(ylabel="Signed FC–SC correlation",ylim=(-.10,.62),yticks=[0,.2,.4,.6])
        axes[bi,2].set(ylabel="Empirical pattern correlation",ylim=(-.06,.25),yticks=[0,.1,.2])
        for ci,ax in enumerate(axes[bi]):
            panel(ax,"abcdef"[bi*3+ci]);ax.set_xticks(range(3),["Native","High-pass","Low-pass"])
            ax.tick_params(axis="x",labelrotation=20);ax.set_xlim(-.5,2.5)
            ax.axhline(1 if ci==0 else 0,color="#C6CDD1",lw=.8,zorder=0)
    axes[0,0].legend(handles=[Line2D([],[],color=RATE,marker="s",ls="",label="Rate"),Line2D([],[],color=BOLD,marker="o",ls="",label="BOLD")],frameon=False,loc="lower left")
    DATA["fig4_transmission"]=rows;save(fig,"fig4_transmission_power_and_fc")


def generation():
    dat=js("notes/2026-10-23_klaus_paperfig/figure2_sources.json");rows=dat["rows"]
    for item in dat["sources"]["reports"].values():
        assert digest(source(item["path"]))==item["sha256"]
    for cid,item in dat["sources"]["records"].items():
        p=Path(item["result"]).parent.parent/"records"/(cid+".npz")
        assert digest(source(p))==item["npz_sha256"]
    fig,axes=plt.subplots(1,3,figsize=(WIDTH,4.3),layout="constrained")
    ax=axes[0]
    for x,arm in enumerate(("native","hpass","lpass","isolated")):
        vals=[r["value"] for r in rows if r["panel"]=="A" and
              ((r["group"]=="complementary" and r["arm"]==arm and r["units"]=="rate^2") or
               (arm=="isolated" and r["group"]=="isolation"))]
        points(ax,x,vals,PLUS if arm!="isolated" else "#AA7B91",hollow=arm=="isolated",width=.07)
    refs=[r["value"] for r in rows if r["panel"]=="A" and r["group"]=="isolation block reference"]
    points(ax,.20,refs,"#A7B0B5","s",hollow=True,width=.02)
    ax.text(2.9,1e-22,"Numerical\nresidual",ha="center",fontsize=8.5,color="#8E6277")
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
            ax.scatter(xx,md,s=24,marker="o" if j==0 else "s",color=cc,zorder=3)
    ax.axvline(1.5,color="#C6CDD1",lw=.8)
    ax.set(ylim=(0,1.05),xlim=(-.5,3.5),ylabel="Held-out prediction score",yticks=[0,.25,.5,.75,1])
    ax.set_xticks(range(4),["Native","Notch","LP\ncontrol","LP\nnotch"])
    panel(ax,"c","Beat prediction")
    fig.legend(handles=[Line2D([],[],marker="s",ls="",color=MINUS,label="b: incoming gamma"),Line2D([],[],marker="o",ls="",color=PLUS,label="b: receiver ISO"),Line2D([],[],marker="o",ls="",color=INK,label="c: IC 1401"),Line2D([],[],marker="s",ls="",color=INK,label="c: IC 1402")],ncol=2,loc="outside lower center",frameon=False)
    DATA["fig2_generation"]=dict(table=rows,ratios=contrast_rows)
    save(fig,"fig2_generation_and_beating")


def components():
    rows=[]
    for branch,ids in (("plus",(1401,1402)),("minus",(4101,4102))):
        for r in ids:
            a=load_ping(branch,"native",r,block="natc")
            for w in (0,1):
                total=a["coef"][2,w,0];C=a["bold_component_coef"][:,w]
                # N has two components; M has three. Zero is an exact absence of noise.
                if len(C)==2:C=np.concatenate([C,np.zeros_like(C[:1])])
                coefficient_closure=float(np.linalg.norm(C.sum(0)-total)/np.linalg.norm(total))
                assert coefficient_closure<1e-9
                K=cov(total);V=np.diag(K);D=np.sqrt(np.outer(V,V));F=K/D
                parts=[cov(C[i]) for i in range(3)];parts.append(K-sum(parts))
                power=[float(np.mean(np.diag(v)/V)) for v in parts]
                s=W[IX]-W[IX].mean();ft=F[IX]-F[IX].mean()
                den=np.linalg.norm(s)*np.linalg.norm(ft)
                sc_parts=[float(((v/D)[IX]-(v/D)[IX].mean())@s/den) for v in parts]
                rsc=corr(F[IX],W[IX]);assert abs(sum(sc_parts)-rsc)<1e-12;assert abs(sum(power)-1)<1e-12
                rows.append(dict(branch=branch,realization=r,window=w+1,power=power,sc_contributions=sc_parts,r_sc=rsc,
                                 coefficient_closure=coefficient_closure,
                                 power_closure=abs(sum(power)-1),sc_projection_closure=abs(sum(sc_parts)-rsc)))
    fig,axes=plt.subplots(1,2,figsize=(WIDTH,3.8),layout="constrained")
    for i,(ax,key,label) in enumerate(zip(axes,("power","sc_contributions"),("Fraction of regional BOLD power","Contribution to FC–SC correlation"))):
        for x,branch in enumerate(("plus","minus")):
            these=[r for r in rows if r["branch"]==branch]; vals=np.mean([r[key] for r in these],axis=0)
            pos=neg=0.
            for k,value in enumerate(vals):
                base=pos if value>=0 else neg
                ax.bar(x,value,bottom=base,color=SOURCE_COLORS[k],width=.56,edgecolor="white",linewidth=.7)
                if value>=0:pos+=value
                else:neg+=value
            points(ax,x,[sum(r[key]) for r in these],INK,width=.07)
        ax.set_xticks([0,1],["$\\mathrm{PING}^{+}$\n(no noise)","$\\mathrm{PING}^{-}$\n(noisy)"]);ax.set_ylabel(label);ax.axhline(0,color="#B5BFC4",lw=.8)
        panel(ax,"ab"[i]);ax.set_xlim(-.65,1.65);ax.set_ylim((-.05,1.12) if i==0 else (-.10,.65))
    fig.legend(handles=[Line2D([],[],color=c,lw=6,label=l) for c,l in zip(SOURCE_COLORS,("Local","Incoming","Noise","All cross terms"))],loc="outside lower center",ncol=4,frameon=False)
    DATA["fig5_components"]=rows;save(fig,"fig5_bold_covariance_components")


def sl_contrast():
    report=js("notes/2026-10-22_klaus_slcal/report.json")
    target=js("notes/2026-10-23_kaiti_synthesis/sl_target_scores.json")
    fig,axes=plt.subplots(2,2,figsize=(WIDTH,5.8),layout="constrained"); rows=[]
    for bi,(branch,color) in enumerate((("plus",PLUS),("minus",MINUS))):
        for x,rd in enumerate(("native","X1","X2_local")):
            if rd=="native":p_rate=p_bold=[1]*4
            else:
                p_rate=[v["power_ratio"] for k,v in report.items() if k.startswith("slcal_"+branch+"_") and ("_"+rd+"_rate_w") in k]
                p_bold=[v["power_ratio"] for k,v in report.items() if k.startswith("slcal_"+branch+"_") and ("_"+rd+"_BOLD_w") in k]
            flagged=branch=="plus" and rd=="X1"
            for dx,values,cc,mark in ((-.13,p_rate,RATE,"s"),(.13,p_bold,BOLD,"o")):
                points(axes[bi,0],x+dx,values,cc,mark,hollow=flagged,width=.04)
            ss=target["settings"][branch+"_"+rd];emp=[v["pearson"] for v in ss["empirical"]["windows"].values()];sc=[v["r_sc"] for v in ss["records"]]
            if flagged:
                axes[bi,1].axvspan(x-.35,x+.35,color="#F0F1F2",zorder=0)
                axes[bi,1].text(x,.22,"FC not\nresolved",ha="center",va="center",fontsize=8.5,color="#67767D")
            else:
                points(axes[bi,1],x-.13,sc,color,"o",width=.045)
                points(axes[bi,1],x+.13,emp,color,"D",hollow=True,width=.04)
            rows.append(dict(branch=branch,readout=rd,rate_power=p_rate,bold_power=p_bold,r_sc=sc,empirical_window_scores=emp,diagnostic=flagged))
        axes[bi,0].set_yscale("log");axes[bi,0].set_ylim((1e-10,3) if bi==0 else (.6,1.12))
        if bi==0:axes[bi,0].set_yticks([1e-9,1e-6,1e-3,1])
        else:
            axes[bi,0].set_yticks([.6,.8,1]);axes[bi,0].set_yticklabels(["0.6","0.8","1.0"])
        axes[bi,0].yaxis.set_minor_formatter(NullFormatter());axes[bi,0].axhline(1,color="#C6CDD1",lw=.8)
        axes[bi,0].set_ylabel(("No noise" if bi==0 else "Noisy")+"\nISO power / native PING")
        axes[bi,1].set(ylabel="BOLD FC pattern correlation",ylim=(-.18,.62),yticks=[-.1,0,.2,.4,.6]);axes[bi,1].axhline(0,color="#C6CDD1",lw=.8)
        for ci,ax in enumerate(axes[bi]):
            panel(ax,"abcd"[bi*2+ci]);ax.set_xticks(range(3),["PING","SL\nfirst-order","SL\nquadratic"]);ax.set_xlim(-.5,2.5)
    axes[0,0].legend(handles=[Line2D([],[],color=RATE,marker="s",ls="",label="Rate"),Line2D([],[],color=BOLD,marker="o",ls="",label="BOLD")],loc="lower right",frameon=False)
    axes[0,1].legend(handles=[Line2D([],[],color=INK,marker="o",ls="",label="SC"),Line2D([],[],color=INK,marker="D",markerfacecolor="white",ls="",label="Empirical FC")],loc="upper right",frameon=False)
    DATA["fig3_sl"]=rows;save(fig,"fig3_sl_sigmoid_mixing_contrast")


def noise():
    dat=js("notes/2026-10-23_kaiti_synthesis/noise_crosscheck.json"); rows=dat["comparisons"]
    ens=js("notes/2026-10-23_klaus_noiseens/ensemble_report.json")
    audit=js("notes/2026-10-23_kaiti_synthesis/noise_results_audit.json")
    assert audit["accepted"] and audit["report_sha256"]==digest(ROOT/"notes/2026-10-23_klaus_noiseens/ensemble_report.json")
    for p,h in audit["sources"].items():
        assert digest(source(p))==h
    fig=plt.figure(figsize=(WIDTH,6.2),layout="constrained")
    subfigs=fig.subfigures(2,1,hspace=.08)
    axes=subfigs[0].subplots(1,2)
    colors=("#596A8B","#248479")
    for pi,(signal,ax) in enumerate(zip(("BOLD","BOLD_without_direct_noise"),axes)):
        native=[r["r"] for r in dat["within_model"] if r["test"]=="PING_native" and r["signal"]==signal]
        ax.axhspan(min(native),max(native),color="#DEE2E5",zorder=0)
        for x,model in enumerate(("SL_X1","PING_lpass","PING_hpass")):
            for paired,dx,cc,mark in ((True,-.13,colors[0],"o"),(False,.13,colors[1],"D")):
                values=[r["r"] for r in rows if r["test"]==model and r["signal"]==signal and r["same_seed"]==paired]
                points(ax,x+dx,values,cc,mark,width=.04)
        ax.set_xticks(range(3),["SL first-order","PING low-pass","PING high-pass"]);ax.tick_params(axis="x",labelrotation=20)
        ax.set(ylabel="FC correlation with native $\\mathrm{PING}^{-}$",ylim=(-.07,1.04),xlim=(-.5,2.5),yticks=[0,.25,.5,.75,1])
        panel(ax,"ab"[pi],"Total BOLD" if pi==0 else "Direct BOLD noise subtracted")
    subfigs[0].legend(handles=[Line2D([],[],color=c,marker=m,ls="",label=l) for c,m,l in zip(colors,("o","D"),("Same noise","Crossed noise"))]+[Line2D([],[],color="#DEE2E5",lw=7,label="Native cross-seed range")],loc="outside lower center",ncol=3,frameon=False)
    axes2=subfigs[1].subplots(1,2)
    wcolors=("#227AA1","#B45926")
    for pi,(obs,ax) in enumerate(zip(("BOLD","BOLD_local_incoming"),axes2)):
        for w in (1,2):
            groups=[[r["r"] for r in ens["within"] if r["model"]==m and r["observable"]==obs and r["window"]==w] for m in ("ping","sl")]
            groups.append([r["r"] for r in ens["cross"] if r["observable"]==obs and r["window"]==w])
            groups.append([r["sl_vs_ping"]["mean_fc_r"] for r in ens["ensemble"] if r["observable"]==obs and r["window"]==w])
            for x,values in enumerate(groups):
                points(ax,x+(-.12 if w==1 else .12),values,wcolors[w-1],"o" if w==1 else "^",width=.045)
        ax.set_xticks(range(4),["$\\mathrm{PING}^{-}$\nwithin","$\\mathrm{SL}^{-}$\nwithin","$\\mathrm{SL}^{-}$ / $\\mathrm{PING}^{-}$\npairs","Ensemble\nmeans"])
        ax.set(xlim=(-.5,3.5),ylabel="FC pattern correlation",ylim=(-.02,.40) if pi==0 else (.50,.94))
        ax.set_yticks([0,.1,.2,.3,.4] if pi==0 else [.5,.6,.7,.8,.9])
        panel(ax,"cd"[pi],"Disjoint seeds: total BOLD" if pi==0 else "Disjoint seeds: noise subtracted")
    subfigs[1].legend(handles=[Line2D([],[],color=c,marker=m,ls="",label=l) for c,m,l in zip(wcolors,("o","^"),("Window 1","Window 2"))],loc="outside lower center",ncol=2,frameon=False)
    DATA["fig6_noise"]=dict(original_two_seed=dat,independent_ensemble=ens,audit=audit)
    save(fig,"fig6_shared_and_independent_noise")


if __name__=="__main__":
    schematic();generation();transmission();components();sl_contrast();noise()
    (OUT/"main_figure_data.json").write_text(json.dumps(DATA,indent=2)+"\n")
    (OUT/"source_manifest.json").write_text(json.dumps(SOURCES,indent=2)+"\n")
    (OUT/"figure_checks.json").write_text(json.dumps(CHECKS,indent=2)+"\n")
