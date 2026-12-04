"""Compact article Figures 1, 3, 5 and 6 from frozen October 21–23 evidence.

No neural integrations. Only the four oversized figures are regenerated.
Each figure is generated at its declared placement width;
numeric rows and source hashes are retained. Shared style adopted October 24.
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
OUT = ROOT / "manuscript/figures/jne"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(ROOT / "manuscript/code/ping"))
import paper_style as ps
import r1_stage3 as s3

INK, PLUS, MINUS, RATE, BOLD, SOURCE_COLORS = ps.INK, ps.PLUS, ps.MINUS, ps.RATE, ps.BOLD, ps.SOURCE_COLORS
SOURCES, DATA, CHECKS = {}, {}, {}
ps.apply()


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
    CHECKS[name] = ps.save(fig, name, str(OUT), min_pt=7.0)
    plt.close(fig)


def panel(ax, letter, title=None):
    ps.panel(ax, letter, title)


def points(ax, x, values, color, marker="o", hollow=False, width=.06):
    ps.points(ax, x, values, color, marker, hollow, width)


W = np.asarray(s3.setup()["net"]["W"])
IX = np.triu_indices(82, 1)
DATA["provenance"] = dict(
    sc_sha256=hashlib.sha256(np.ascontiguousarray(W).tobytes()).hexdigest(),
    sc_dtype=str(W.dtype), sc_shape=list(W.shape), sc_matrix=W.tolist(),
    edge_count=len(IX[0]), generator_sha256=digest(Path(__file__)))
source("manuscript/code/ping/plot_paper_compact.py")  # record the active generator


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
    fig = ps.figure(150, 112)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 0.5, 1.05])
    a = fig.add_subplot(gs[0, :]); a.set_axis_off(); a.set_xticks([]); a.set_yticks([]); a.set_xlim(0, 1); a.set_ylim(0, 1)
    panel(a, "a", "Neural transmission and BOLD observation")
    def box(x, y, w, h, text, color):
        a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.01,rounding_size=0.02",
                                  facecolor=color,edgecolor="#9CAAB2",lw=.8))
        a.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=8)
    box(.02,.55,.23,.26,"Sender parcels\nfiring rates $r_j$", "#E5F1F0")
    box(.35,.55,.28,.26,"Filtered deviations $y_j$\n$C=G W y$", "#EDF0F7")
    box(.74,.55,.24,.26,"Receiver PING\nsigmoid rate $r_i$", "#F8ECE4")
    box(.30,.03,.47,.29,"Synaptic BOLD drive\n$X_i=270r_i+p_i+C_i+\\xi_i$", "#EDF3F6")
    for start,end in [((.25,.68),(.35,.68)),((.63,.68),(.74,.68)),((.86,.55),(.69,.32)),((.49,.55),(.49,.32))]:
        a.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=11,lw=1.1,color=INK))
    a.text(.88,.18,"Linear\nhemodynamics",ha="center",va="center",fontsize=8)
    a.add_patch(FancyArrowPatch((.77,.18),(.80,.18),arrowstyle="-|>",mutation_scale=11,color=INK))
    a.text(.02,.15,"$\\xi=0$: $\\mathrm{PING}^{+}$\n$\\xi\\ne0$: $\\mathrm{PING}^{-}$",fontsize=8,va="center")
    b = fig.add_subplot(gs[1,:]); b.set_axis_off(); b.set_xticks([]); b.set_yticks([]); panel(b,"b","Removal and diagnostic restoration of quadratic mixing")
    b.text(.01,.80,r"PING: $r=\sigma(v_*+\delta v)=\sigma_*+\sigma'_*\delta v+\frac{1}{2}\sigma''_*(\delta v)^2+\cdots$",fontsize=8.5)
    b.text(.01,.50,r"SL primary: $\dot z_i=\lambda_i z_i+c_i|z_i|^2z_i+$ coupling and input;  $r_1=r_*+2\,\mathrm{Re}(g_1z)$",fontsize=8)
    b.text(.01,.19,r"Add-back: $r_2=r_1+s_{11}|z|^2+\mathrm{Re}(g_{20}z^2)$; a separate observation on the same trajectory.",fontsize=8)
    c = fig.add_subplot(gs[2,0]); panel(c,"c","Transmission filters")
    f = np.logspace(-3,2.3,1200); L=(1+1j*f/5)**-4
    c.semilogx(f,abs(L)**2,color=PLUS,lw=1.3,label="Low-pass")
    c.semilogx(f,abs(1-L)**2,color=MINUS,lw=1.3,label="High-pass")
    c.axvspan(.01,.1,color="#D8EAF1",alpha=.7); c.axvspan(25,60,color="#F7E8D4",alpha=.7)
    c.set(xlabel="Frequency (Hz)",ylabel="Transmission power gain",xlim=(.0006,200),ylim=(0,2.1))  # a little left room keeps the first tick label off the y-axis "0"
    c.legend(frameon=False,loc="upper left"); c.set_yticks([0,1,2]); c.set_xticks([.001,.01,.1,1,10,100]); c.xaxis.set_minor_formatter(NullFormatter())
    d=fig.add_subplot(gs[2,1]);d.set_axis_off();d.set_xticks([]);d.set_yticks([]);panel(d,"d","Selected operating points")
    d.text(.02,.86,"$\\mathrm{PING}^{+}$  •  no noise",color=PLUS,weight="bold",fontsize=8.5)
    d.text(.02,.76,"Above local Hopf; sustained gamma\n$G=324.01$, $\\beta/\\beta_H=-1.5$",linespacing=1.5,va="top")
    d.text(.02,.40,"$\\mathrm{PING}^{-}$  •  noise-driven",color=MINUS,weight="bold",fontsize=8.5)
    d.text(.02,.30,"Below local Hopf\n$G=427.93$, $\\beta/\\beta_H=+0.5$",linespacing=1.5,va="top")
    save(fig,"fig1_model_and_contrast")


def transmission():
    empirical = js("notes/2026-10-23_kaiti_synthesis/empirical_filter_scores.json")
    fig, axes = ps.subplots(2,3,150,88)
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
                points(axes[bi,0],arm_i+offset,[r[signal] for r in arows],cc,mark,width=.04)
            points(axes[bi,1],arm_i,[r["r_sc"] for r in arows],color,width=.06)
            e=empirical["ensembles"][branch+"_"+arm]["windows"]
            points(axes[bi,2],arm_i,[v["pearson"] for v in e.values()],color,width=.04)
        axes[bi,0].set_yscale("log");axes[bi,0].set_ylim((1e-6,2) if bi==0 else (.8,1.12))
        if bi==0: axes[bi,0].set_yticks([1e-6,1e-4,1e-2,1])
        else:
            axes[bi,0].set_yticks([.8,.9,1,1.1]);axes[bi,0].set_yticklabels(["0.8","0.9","1.0","1.1"])
        axes[bi,0].yaxis.set_minor_formatter(NullFormatter())
        axes[bi,0].set_ylabel(("$\\mathrm{PING}^{+}$ (no noise)" if bi==0 else "$\\mathrm{PING}^{-}$ (noisy)")+"\nPower / native")
        axes[bi,1].set(ylabel="Signed FC–SC correlation",ylim=(-.10,.62),yticks=[0,.2,.4,.6])
        axes[bi,2].set(ylabel="Empirical pattern correlation",ylim=(-.06,.25),yticks=[0,.1,.2])
        for ci,ax in enumerate(axes[bi]):
            panel(ax,"abcdef"[bi*3+ci]);ax.set_xticks(range(3),["Native","High-\npass","Low-\npass"])
            ax.set_xlim(-.5,2.5)
            ax.axhline(1 if ci==0 else 0,color="#C6CDD1",lw=.8,zorder=0)
    axes[0,0].legend(handles=[Line2D([],[],color=RATE,marker="s",ls="",label="Rate"),Line2D([],[],color=BOLD,marker="o",ls="",label="BOLD")],frameon=False,loc="lower left")
    DATA["fig4_transmission"]=rows;save(fig,"fig4_transmission_power_and_fc")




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
    fig,axes=ps.subplots(1,2,100,72)
    for i,(ax,key,label) in enumerate(zip(axes,("power","sc_contributions"),("Fraction of regional BOLD power","Contribution to FC–SC correlation"))):
        for x,branch in enumerate(("plus","minus")):
            these=[r for r in rows if r["branch"]==branch]; vals=np.mean([r[key] for r in these],axis=0)
            pos=neg=0.
            for k,value in enumerate(vals):
                base=pos if value>=0 else neg
                ax.bar(x,value,bottom=base,color=SOURCE_COLORS[k],width=.5,edgecolor="white",linewidth=.6)
                if value>=0:pos+=value
                else:neg+=value
            points(ax,x,[sum(r[key]) for r in these],INK,width=.05)
        ax.set_xticks([0,1],["$\\mathrm{PING}^{+}$\n(no noise)","$\\mathrm{PING}^{-}$\n(noisy)"]);ax.set_ylabel(label);ax.axhline(0,color="#B5BFC4",lw=.8)
        panel(ax,"ab"[i]);ax.set_xlim(-.65,1.65);ax.set_ylim((-.05,1.12) if i==0 else (-.10,.65))
    fig.legend(handles=[Line2D([],[],color=c,lw=5,label=l) for c,l in zip(SOURCE_COLORS,("Local","Incoming","Noise","All cross terms"))],loc="outside lower center",ncol=2,frameon=False,handlelength=1.6,handletextpad=0.7,columnspacing=2.0)
    DATA["fig5_components"]=rows;save(fig,"fig5_bold_covariance_components")


def sl_contrast():
    report=js("notes/2026-10-22_klaus_slcal/report.json")
    target=js("notes/2026-10-23_kaiti_synthesis/sl_target_scores.json")
    fig,axes=ps.subplots(2,2,130,100); rows=[]
    for bi,(branch,color) in enumerate((("plus",PLUS),("minus",MINUS))):
        for x,rd in enumerate(("native","X1","X2_local")):
            if rd=="native":p_rate=p_bold=[1]*4
            else:
                p_rate=[v["power_ratio"] for k,v in report.items() if k.startswith("slcal_"+branch+"_") and ("_"+rd+"_rate_w") in k]
                p_bold=[v["power_ratio"] for k,v in report.items() if k.startswith("slcal_"+branch+"_") and ("_"+rd+"_BOLD_w") in k]
            flagged=branch=="plus" and rd=="X1"
            for dx,values,cc,mark in ((-.13,p_rate,RATE,"s"),(.13,p_bold,BOLD,"o")):
                points(axes[bi,0],x+dx,values,cc,mark,hollow=flagged,width=.035)
            ss=target["settings"][branch+"_"+rd];emp=[v["pearson"] for v in ss["empirical"]["windows"].values()];sc=[v["r_sc"] for v in ss["records"]]
            if flagged:
                axes[bi,1].axvspan(x-.35,x+.35,color="#F0F1F2",zorder=0)
                axes[bi,1].text(x,.22,"FC not\nresolved",ha="center",va="center",fontsize=7.5,color="#67767D")
            else:
                points(axes[bi,1],x-.13,sc,color,"o",width=.035)
                points(axes[bi,1],x+.13,emp,color,"D",hollow=True,width=.035)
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




if __name__=="__main__":
    schematic();transmission();components();sl_contrast()
    (OUT/"main_figure_data.json").write_text(json.dumps(DATA,indent=2)+"\n")
    (OUT/"source_manifest.json").write_text(json.dumps(SOURCES,indent=2)+"\n")
    (OUT/"figure_checks.json").write_text(json.dumps(CHECKS,indent=2)+"\n")
