"""Regenerate selected panels without editing the distributed figures."""
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import style as ps

HERE = Path(__file__).resolve().parent
WIDTH = 166
N = 82
PAIR = np.triu_indices(82, 1)
TEAL, PURPLE, SLATE, PALE = "#267E80", "#75538A", "#516877", "#F1F4F6"
ROLE = {"cycle": ps.PLUS, "damped": ps.MINUS}
MODE = {"cycle": ("Self-sustaining", "o"), "damped": ("Damped", "s")}


def archived(name):
    return json.loads((HERE / (name + ".json")).read_text())


def save(fig, stem, data, source, out):
    with matplotlib.rc_context({"pdf.compression": 9}):
        fig.savefig(out / archived("names")[stem], metadata={"CreationDate": None})
    plt.close(fig)


def high_phase(f):
    """Evaluate the all-pass filter used for the phase control."""
    s = 2j*np.pi*f
    a, ga = .4854105627533672, .5096905588130168
    b, gb = .6755105313399706, .19468446972164521
    p = .3150060890913716
    y = (s-p)/(s+p)
    for w, g in ((a, ga), (b, gb)):
        y *= (s*s-g*s+w*w)/(s*s+g*s+w*w)
    return y


def draw(info,out):
    measured,predicted=map(np.asarray,(info['simulated'],info['predicted']))
    rows=info['steps']['4000']
    assert measured.shape==predicted.shape==(3321,)
    assert abs(np.linalg.norm(predicted-measured)/np.linalg.norm(measured)-rows[-1]['relative_error'])<2.e-12
    fig=plt.figure(figsize=ps.mm(WIDTH,57))
    left=fig.add_axes([.039,.254,.220,.641])
    mid=fig.add_axes([.392,.188,.243,.707])
    right=fig.add_axes([.737,.188,.248,.707])
    for ax,l,title in [(left,'a','Change in FC'),(mid,'b','All parcel pairs'),(right,'c','Leading FC pattern')]:
        ps.panel(ax,l,title)
    m=np.full((N,N),np.nan)
    m[PAIR]=m[PAIR[::-1]]=measured
    assert min(measured.min(),predicted.min())>-.10 and max(measured.max(),predicted.max())<.50
    upper=.35 if max(measured.max(),predicted.max())<.35 else .50
    ticks=[0,.1,.2,.3] if upper==.35 else [0,.2,.4]
    col=LinearSegmentedColormap.from_list('signed',['#296494','#F8F9F7','#AA3847'],N=257)
    col.set_bad('#B8C2C7')
    im=left.imshow(m,cmap=col,norm=TwoSlopeNorm(0,-.10,upper),aspect='auto',interpolation='none')
    for pos in (33.5,67.5):
        left.axvline(pos,color='#607681',lw=.55)
        left.axhline(pos,color='#607681',lw=.55)
    for axis in (left.xaxis,left.yaxis):
        axis.set_ticks([16.5,50.5,74.5],['L','R','S'])
    left.tick_params(length=0)
    cb=fig.colorbar(im,cax=fig.add_axes([.039,.107,.220,.038]),orientation='horizontal',ticks=[-.10,0,upper])
    cb.ax.set_xticklabels(['−0.10','0',f'+{upper:.2f}'])
    cb.ax.tick_params(length=1.5,pad=1.)
    for ax in (mid,right):
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#DFE5E8',lw=.47)
    mid.plot([-.105,upper+.01],[-.105,upper+.01],color=ps.INK,ls=(0,(3,1.8)),lw=.95,zorder=3)
    mid.scatter(measured,predicted,s=6.,color=TEAL,alpha=.7,lw=0)
    mid.set(xlim=(-.105,upper+.01),ylim=(-.105,upper+.01),xticks=ticks,yticks=ticks,
            xlabel='Simulated change',ylabel='Predicted change')
    eps=np.array([r['epsilon'] for r in rows])
    right.plot(eps,[r['predicted_deg'] for r in rows],lw=1.55,color=PURPLE,label='Predicted')
    right.plot(eps,[r['observed_deg'] for r in rows],ls='none',marker='o',ms=4,mfc='white',
               mec=ps.INK,mew=1,label='Simulated')
    right.set(xlim=(-.035,1.04),ylim=(-.55,15),xticks=[0,.5,1.],yticks=[0,5,10,15],
              xlabel='Fraction of full curvature',ylabel='Rotation (degrees)')
    right.set_xticklabels(['0','0.5','1'])
    right.legend(loc='upper left',handlelength=1.52,handletextpad=.45,borderaxespad=.18,labelspacing=.33)
    save(fig,'two_tones',info,__file__,out)



def generation(out):
    # The noise-free and externally driven experiments have different denominators.
    unforced = archived("unforced_exchange")
    group = unforced["paired_ratios"]["lfast"]
    assert len(set(unforced["keys"])) == 6
    ratios = archived("ratios")
    fig = plt.figure(figsize=ps.mm(WIDTH, 64))
    a = fig.add_axes([.083, .225, .405, .663])
    b = fig.add_axes([.600, .225, .383, .663])
    ps.panel(a, "a", "Gamma attenuated, no noise")
    ps.panel(b, "b", "Fast thalamic input alone")
    labels = {"gamma_incoming": "Incoming\ngamma", "gamma_voltage": "Local\ngamma",
              "slow_rate_power": "Firing rate\nISFs", "BOLD_power_native_normalizer": "BOLD\nISFs"}
    a.set(xlim=(-.48, 3.48), ylim=(-8.8, 1.65), ylabel="Log power ratio (base 10)")
    a.set_xticks(range(4), list(labels.values()))
    a.set_yticks(range(-8, 1, 2))
    a.axhline(0, ls="--", color=SLATE, lw=.85)
    for x, name in enumerate(labels):
        values = np.log10(group[name])
        assert values.shape == (6,) and np.all(np.isfinite(values))
        mean = values.mean()
        a.plot([x, x], [0, mean], color="#DCD1E3", lw=6., zorder=1, solid_capstyle="butt")
        a.plot([x-.31, x+.31], [mean, mean], lw=1.25, color=PURPLE, zorder=2)
        a.plot(x + np.linspace(-.20, .20, 6), values, "o", ms=3.3, mec=PURPLE,
               mew=.8, mfc="white", zorder=3)
        if x > 0:
            label = f"{100 * 10**mean:.0f}%" if x == 1 else f"{100 * 10**mean:.3f}%"
            a.text(x, mean + .56 if x == 1 else mean - .64, label,
                   ha="center", va="bottom" if x == 1 else "top", color=PURPLE)
    b.set(xlim=(-.5, 1.5), ylim=(0, 117), ylabel="ISF power (% of fitted value)")
    b.set_yticks([0, 25, 50, 75, 100])
    b.set_xticks([0, 1], [m[0] for m in MODE.values()])
    for j, branch in enumerate(MODE):
        color = ROLE[branch]
        for k, key in enumerate(("rate", "bold")):
            x = j + (k-.5)*.36
            low, mean, high = (100*ratios[branch][key][s] for s in ("lower", "mean", "upper"))
            b.bar(x, mean, .29, facecolor=color if k else "white", edgecolor=color, lw=1., zorder=2)
            b.errorbar(x, mean, yerr=[[mean-low], [high-mean]], fmt="none", ecolor=ps.INK,
                       elinewidth=.9, capsize=2, zorder=3)
            b.text(x, high+3, f"{mean:.0f}%", ha="center", va="bottom", color=ps.INK)
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(facecolor=c, edgecolor=SLATE, label=s)
                      for c, s in (("white", "Firing rate"), (SLATE, "BOLD"))],
             loc="upper center", bbox_to_anchor=(.5, -.155), ncol=2, handlelength=1.1)
    for ax in (a, b):
        ax.tick_params(axis="x", length=0, pad=5)
    save(fig, "fast_drive", dict(noise_free=group, thalamic=ratios), __file__, out)


def paired_inputs(out):
    import input_effects as inputs
    with np.load(HERE / "pooled.npz") as data:
        d = {reg: inputs.summary(data, reg) for reg in inputs.REGIMES}
    fig=plt.figure(figsize=ps.mm(WIDTH,79))
    handles=[]
    for j,title in enumerate(('Mean simulated BOLD FC','Pearson’s r for SC and simulated FC')):
        ax=fig.add_axes((.078+.481*j,.18,.395,.585))
        ps.panel(ax,'ab'[j],title,5.)
        ax.set_ylim([(0.,.61),(.27,.65)][j])
        ticks=([0.,.2,.4,.6],[.3,.4,.5,.6])[j]
        ax.set_yticks(ticks,['%g'%k for k in ticks])
        ax.set_xlim(-.45,2.45)
        ax.set_xticks([0.,1.,2.],['No extra\ninput','Separate\nwaveforms','Shared\nwaveform'])
        ax.spines[['right','top']].set_visible(False)
        ax.tick_params(axis='x',length=0,pad=4)
        for y in ticks:
            ax.axhline(y,color=ps.GUIDE,lw=.5,zorder=1)
        for i,k in enumerate(inputs.REGIMES):
            shade=ROLE[k]
            y=[d[k][arm]['value'][j] for arm in inputs.ORDER]
            e=[d[k][arm]['se'][j] for arm in inputs.ORDER]
            marker=['o','s'][i]
            ax.errorbar([0.,1.,2.],y,yerr=e,color=shade,lw=1.55,elinewidth=1.,capsize=3.,
                        marker=marker,ms=5.,zorder=3,markeredgewidth=.9)
            if j==0:
                handles.append(Line2D([],[],color=shade,lw=1.55,marker=marker,ms=5.,
                                      label=['Self-sustaining PING','Damped PING'][i]))
            for pos,v in enumerate(y):
                lift=((-3.2 if i==0 else 3.2) if pos==0 and j==0 else 0.)
                side=pos-1
                if not side:
                    lift=9. if i==1-j else -10.
                ax.annotate(f'{v:.2f}',(pos,v),xytext=(side*5.,lift),
                            textcoords='offset points',ha=['right','center','left'][pos],va='center',
                            fontsize=8.1,color=ps.INK,bbox=dict(facecolor='white',edgecolor='none',pad=.3))
    fig.legend(handles=handles,ncol=2,frameon=False,bbox_to_anchor=(.51,1.0),loc='upper center',
               handlelength=2.2,handletextpad=.7,columnspacing=2.5)
    save(fig, "paired_structure", d, __file__, out)


def transmission(out):
    data = archived("slow_transmission")
    assert data["labels"] == ["Ordinary", "Phase control", "High-pass", "Restored in BOLD"]
    selected = [0, 2, 3]
    rows = ["Ordinary", "Slow rates filtered", "Restored in BOLD"]
    fig = plt.figure(figsize=ps.mm(WIDTH, 58))
    for k, (key, title) in enumerate([("alignment", "BOLD FC and SC"), ("power", "Infraslow BOLD power")]):
        ax = fig.add_axes([(.199, .634)[k], .195, .344, .558])
        ps.panel(ax, "ab"[k], title, pad=5)
        ax.set_ylim(2.5, -.5)
        ax.set_yticks(range(3), rows if not k else [""]*3)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.set_xlim((-.04, .55) if not k else (-.045, 1.085))
        ax.set_xticks(np.arange(6)/10 if not k else np.arange(6)/5)
        ax.set_xlabel(["Correlation across pairs", "Fraction of ordinary power"][k])
        for y in range(3):
            ax.axhline(y, color=ps.GUIDE, lw=.6, zorder=0)
        ax.axvline(k, color=SLATE, lw=.8, ls="--", zorder=1)
        for j, (branch, (_, marker)) in enumerate(MODE.items()):
            for i, index in enumerate(selected):
                y = i + (j-.5)*.32
                lower, mean, upper = data["rows"][branch][key][index]
                assert lower <= mean <= upper
                ax.plot((lower, upper), (y, y), lw=1.4, color=ROLE[branch], zorder=2)
                ax.plot(mean, y, marker, ms=4.2, mfc="white", mec=ROLE[branch], mew=1, zorder=3)
    fig.legend(handles=[Line2D([], [], marker=m, ms=4., mfc="white", color=ROLE[reg], label=lab)
                        for reg, (lab, m) in MODE.items()],
               loc="upper center", bbox_to_anchor=(.59, 1.01), ncol=2, columnspacing=2.)
    save(fig, "slow_observation", dict(original=data, selected=selected), __file__, out)


def phase(out):
    data = archived("filters")
    f = np.array(data["slow_bins"])
    cosine = np.real(high_phase(f))
    np.testing.assert_allclose(cosine, data["high_control_cosine"], atol=1e-14)
    assert np.array_equal(np.arange(10, 101)/1000, f)
    masks = [cosine < -.5, abs(cosine) <= .5, cosine > .5]
    assert [int(m.sum()) for m in masks] == archived("slow_transmission")["counts"]
    fig = plt.figure(figsize=ps.mm(WIDTH, 47))
    a = fig.add_axes([.198, .245, .767, .627])
    ps.panel(a, "e", "Phase of the high-pass filter")
    a.set(xlim=(.009, .101), ylim=(-1.12, 1.12), xlabel="Frequency (Hz)", ylabel="cos φ")
    a.set_xticks(np.arange(1, 11)/100)
    a.set_yticks([-1, -.5, 0, .5, 1], ["−1", "−0.5", "0", "0.5", "1"])
    a.axhspan(-.5, .5, facecolor="#F1F4F6")
    for y in (-.5, .5):
        a.axhline(y, color=SLATE, lw=.7, ls="--")
    a.plot(f, cosine, color=TEAL, lw=1.05)
    a.plot(f, cosine, "o", color=TEAL, ms=2.)
    save(fig, "slow_phase", dict(freq=f, cosine=cosine), __file__, out)


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    out.mkdir(exist_ok=True, parents=True)
    names = archived("names")
    if any((out / f).exists() for f in names.values()):
        raise FileExistsError("Use a new output directory to preserve the existing panels.")
    ps.apply()
    draw(archived("two_tones"), out)
    import power
    rows = archived("power")
    save(power.draw(rows), "sent_rate_power", rows, __file__, out)
    paired_inputs(out)
    ps.apply(base=8.5, tick=8.25)
    generation(out)
    transmission(out)
    phase(out)
    plt.rcdefaults()
    import matrices
    matrices.main(out)
    plt.rcdefaults()
    import polarization
    polarization.polarization(HERE.parent / 'controls/polarization.npz', out)
    assert all((out / name).is_file() for name in names.values())
    print("Wrote", len(names), "panels to", out)
