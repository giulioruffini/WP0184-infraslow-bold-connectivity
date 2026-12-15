"""Draw Figure 11 from the 96 matched polarization records."""
from pathlib import Path
import json

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
WIDTH = 166
INK = '#22343B'
TEXT = '#566770'
LINE = '#94A4A9'
PURPLE = '#79538B'
TEAL = '#267878'
SOFT = '#EFF4F5'
TINT = '#E4F2EF'
mpl.rcParams.update({
    'font.family':'sans-serif','font.sans-serif':['Helvetica Neue','Arial','DejaVu Sans'],
    'font.size':8.45, 'font.weight':'normal', 'text.color':INK,
    'axes.labelcolor':INK, 'axes.edgecolor':LINE, 'axes.linewidth':.6,
    'axes.unicode_minus':True,'xtick.color':TEXT,'ytick.color':TEXT,
    'xtick.labelsize':8.3, 'ytick.labelsize':8.3,
    'pdf.fonttype':42, 'figure.dpi':152, 'savefig.facecolor':'white',
    'axes.facecolor':'white','mathtext.fontset':'stixsans',
})


def panel(fig,x,y,w,h):
    return fig.add_axes([x/WIDTH,y/fig.mm,w/WIDTH,h/fig.mm])


def sheet(h):
    fig=plt.figure(figsize=(WIDTH/25.4,h/25.4))
    fig.mm=h
    return fig


def text(fig,x,y,s,ha='left',size=8.5,**kwargs):
    return fig.text(x/WIDTH,y/fig.mm,s,ha=ha,va='center',fontsize=size,**kwargs)


def heading(fig,x,y,letter,title):
    text(fig,x,y,f'({letter})',weight='bold',size=9.6)
    text(fig,x+6,y,title,weight='medium',size=9.6)


def save(fig, out, key, title):
    names = json.loads((HERE / "names.json").read_text())
    fig.savefig(out / names[key], metadata=dict(Title=title, CreationDate=None, ModDate=None))
    plt.close(fig)


def summarize(file):
    """Use all matched starts. The outer product is pooled over ten windows upstream."""
    with np.load(file,allow_pickle=False) as rec:
        b=rec['power']
        local=rec['local']
        fc=rec['fc']
        labels=list(rec['labels'])
        home=labels.index('R_rostralmiddlefrontal')
        assert rec['target'].item()=='L_rostralmiddlefrontal'
        assert len(set(rec['keys']))==8
        np.testing.assert_array_equal(rec['tonic'],[-1,0,1,2])
        np.testing.assert_array_equal(rec['offset'],[0.,.5,-.5])
        rows=rec['rows'].reshape(4,3,8,11)
    assert b.shape==(4,3,8,3) and fc.shape==(4,3,8,81)
    own,mean,_=b.transpose(3,0,1,2)
    ref=own*np.square(mean/mean[:,:1])
    np.testing.assert_allclose(ref,rows[:,:,:,10],rtol=4e-11,atol=1e-18)
    np.testing.assert_allclose(fc.mean(-1),rows[:,:,:,4],rtol=0.,atol=2e-13)
    draws=np.random.default_rng(20261128).integers(0,8,(20000,8))
    def interval(x):
        return np.concatenate([x.mean(-1,keepdims=True),
            np.percentile(x[:,:,draws].mean(-1),[2.5,97.5],axis=2).transpose(1,2,0)],axis=2)
    fr=np.array([[local[(local[:,0]==t)&(local[:,1]==u),3] for u in (0.,.5,-.5)]
                 for t in (-1,0,1,2)])
    assert fr.shape==(4,3,8)
    effect=fc[:,1:]-fc[:,:1]
    result=dict(rate_change=interval(fr[:,1:]-fr[:,:1]),
        rate_percent=100*np.expm1(interval(np.log(rows[:,1:,:,3]/rows[:,:1,:,3]))),
        bold_percent=100*np.expm1(interval(np.log(ref[:,1:]/ref[:,:1]))),
        own_percent=100*np.expm1(interval(np.log(own[:,1:]/own[:,:1]))),
        mean_fc=interval(effect.mean(-1)), by_link=effect.mean(2))
    recorded=json.loads((HERE.parent/'controls/reversals.json').read_text())
    for row in recorded['results']:
        i,j=int(row['tonic_equivalent_mV']+1),int(row['field_mV']<0)
        for k,r in (('rate_percent','rate'),('bold_percent','bold'),('own_percent','own'),('mean_fc','FC')):
            y=np.array(row[r])
            if r!='FC':
                y=100*(y-1.)
            np.testing.assert_allclose(result[k][i,j],y,atol=1e-9,rtol=1e-10)
    counts=(result['by_link']>0).sum(-1)
    np.testing.assert_array_equal(counts,[[32,39],[56,34],[8,74],[55,25]])
    np.testing.assert_array_equal((result['by_link'][2]*result['by_link'][3]<0).sum(-1),[51,55])
    for row in json.loads((HERE/'target.json').read_text())['measurements']:
        if abs(row['offset'])!=.5:
            continue
        i,j=int(row['tonic']+1),int(row['offset']<0)
        np.testing.assert_allclose(result['rate_change'][i,j],row['mean_rate_change'],rtol=1.e-10)
    return result,home


def swarm(y,ax,home):
    """Offset tied or nearby points horizontally. Never displace a value vertically."""
    width=ax.get_window_extent().width
    height=ax.get_window_extent().height
    yrange=ax.get_ylim()[1]-ax.get_ylim()[0]
    scale=height/yrange
    sx=width/(ax.get_xlim()[1]-ax.get_xlim()[0])
    x=np.zeros(len(y))
    d=1.48*ax.figure.dpi/72.
    order=np.r_[home,np.argsort(y)[np.argsort(y)!=home]]
    for k,index in enumerate(order):
        prev=order[:k]
        dy=scale*(y[index]-y[prev])
        sep=np.where(prev==home,3.98*ax.figure.dpi/72.,d)
        for a in range(90):
            q=((-1.)**a)*((a+1)//2)*d/sx
            if np.all((sx*(q-x[prev]))**2+dy**2>=.995*sep*sep):
                x[index]=q
                break
        else:
            raise RuntimeError('No space for a point.')
    return x


def polarization(file, out):
    r,home=summarize(file)
    fig=sheet(137)
    x=np.arange(4)
    colors=(PURPLE,TEAL)
    shapes=('s','o')
    for j,title in enumerate(('Mean pyramidal firing rate','Infraslow firing-rate power',
                              'Infraslow BOLD power','Mean target FC',
                              'Target connections during depolarization',
                              'Target connections during hyperpolarization')):
        col=j%2
        y=(102,59,13)[j//2]
        x0=col*84
        heading(fig,x0+.5,y+(28 if j<4 else 34),'abcdef'[j],title)
        ax=panel(fig,x0+16,y,64,23.7 if j<4 else 29.7)
        ax.set_xlim(-.53,3.53)
        ax.spines[['right','top']].set_visible(False)
        ax.set_xticks(x,['−1','0 (fitted)','+1','+2'])
        ax.tick_params(length=2.5,pad=2)
        ax.axhline(0,color=LINE,lw=.84,zorder=1)
        if j==0:
            ax.set(ylim=(-.035,.035),yticks=[-.03,-.02,-.01,0,.01,.02,.03],
                   yticklabels=['−0.03','−0.02','−0.01','0','0.01','0.02','0.03'])
            ax.set_ylabel('Change (s⁻¹)',labelpad=2)
        elif j==1:
            ax.set(ylim=(-41,61),yticks=[-40,-20,0,20,40,60])
            ax.set_ylabel('Change (%)',labelpad=3)
        elif j==2:
            ax.set(ylim=(-25,30),yticks=[-20,-10,0,10,20,30])
            ax.set_ylabel('Change (%)',labelpad=3)
        else:
            if j==3:
                ax.set(ylim=(-.031,.031),yticks=[-.03,-.02,-.01,0,.01,.02,.03],
                       yticklabels=['−0.03','−0.02','−0.01','0','0.01','0.02','0.03'])
            else:
                ax.set(ylim=(-.094,.094),yticks=[-.08,-.04,0,.04,.08],
                       yticklabels=['−0.08','−0.04','0','0.04','0.08'])
            ax.set_ylabel('Change in FC',labelpad=2)
        if j<4:
            ary=r[('rate_change','rate_percent','bold_percent','mean_fc')[j]]
            for k,(c,m) in enumerate(zip(colors,shapes)):
                z,lo,hi=ary[:,k].T
                ax.errorbar(x-.108+k*.216,z,yerr=[z-lo,hi-z],linestyle='none',marker=m,
                       markersize=4.5,mew=.92,color=c,elinewidth=1.1,capsize=2.6,zorder=3)
        else:
            c=colors[col]
            for i,a in enumerate(r['by_link'][:,col]):
                dx=swarm(a,ax,home)
                if np.max(abs(dx))>.45:
                    raise RuntimeError(str((i,j,dx.min(),dx.max())))
                keep=np.arange(81)!=home
                ax.scatter(i+dx[keep],a[keep],s=1.77,color=c,alpha=.83,lw=0,zorder=2)
                ax.plot(i+dx[home],a[home],'D',mfc='white',mec=INK,ms=4.15,mew=.95,
                        linestyle='none',zorder=4)
            ax.set_xlabel('Tonic increment (mV equivalent)',labelpad=2.5)
    keys=[('s',PURPLE,'Depolarization (+0.5 mV)'),('o',TEAL,'Hyperpolarization (−0.5 mV)'),
          ('D',INK,'Right homologue')]
    for x0,(kind,c,tag) in zip([20,68,124],keys):
        marker=mpl.lines.Line2D([x0/WIDTH],[134.4/fig.mm],transform=fig.transFigure,
                marker=kind,ls='none',mec=c,mfc='white' if kind=='D' else c,ms=4.3,mew=1.)
        fig.add_artist(marker)
        text(fig,x0+3,134.4,tag)
    save(fig, out, "focal_offsets", "Local BOLD power and connectivity during simulated polarization")
