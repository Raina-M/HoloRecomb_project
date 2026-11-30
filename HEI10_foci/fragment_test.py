"""Response Fig. 5: HEI10a foci on traced SC fragments (data: M. Castellani, HEI10a_foci_data_package).
Null: same number of foci per nucleus placed at random along the traced SC (probability proportional to fragment length,
minimum separation 0.3 um on a fragment); 16% of foci placed within 0.3 um of a fragment end to match the observed excess at ends."""
import pandas as pd, numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
X = 'results/results.xlsx'
fr=pd.read_excel(X,'Fragments'); nu=pd.read_excel(X,'Nuclei').set_index('nucleus'); fo=pd.read_excel(X,'Foci_called')
rng=np.random.default_rng(1); q=0.16; S=10000
def sim(counts):
    out=[]
    for s in range(S):
        tot=0
        for n,g in fr.groupby('nucleus'):
            k=int(counts[n]); L=g.length_um.values; p=L/L.sum()
            while True:
                f=rng.choice(len(L),k,p=p); x=rng.uniform(0,L[f]); e=rng.uniform(0,np.minimum(0.3,L[f]))
                end=rng.uniform(0,1,k)<q; side=rng.integers(0,2,k); x=np.where(end,np.where(side==0,e,L[f]-e),x)
                if all(not(len(xs:=np.sort(x[f==i]))>1 and np.min(np.diff(xs))<0.3) for i in np.unique(f)): break
            tot+=(np.bincount(f)>=2).sum()
        out.append(tot)
    return np.array(out)
r=sim(nu.n_foci); obs=int((fo.groupby(['nucleus','fragment']).size()>=2).sum())
P=(np.sum(r<=obs)+1)/(S+1)
st=dict(n_nuclei=10,foci_mean=float(nu.n_foci.mean()),foci_sd=float(nu.n_foci.std()),n_fragments=int(len(fr)),frag_median=float(fr.length_um.median()),frag_max=float(fr.length_um.max()),
        observed_fragments_2foci=obs,expected_mean=float(r.mean()),expected_95=np.percentile(r,[2.5,97.5]).tolist(),P=float(P),
        foci_within_0p3um_of_end=float((np.minimum(fo.position_on_fragment_um,fo.fragment_length_um-fo.position_on_fragment_um)<=0.3).mean()))
json.dump(st,open('fragment_test_stats.json','w'),indent=1); print(st)
plt.rcParams.update({'font.family':'Arial','font.size':6.5,'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,'xtick.major.size':2.5,'ytick.major.size':2.5,
 'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.formatter.use_mathtext':False})
W,H=120,55; fig=plt.figure(figsize=(W/25.4,H/25.4))
def ax_mm(x,y,w,h): return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
C='#B5267F'
ax=ax_mm(12,6,30,38); y=nu.n_foci.values; x=np.random.default_rng(3).uniform(-0.15,0.15,len(y))
ax.scatter(x,y,s=12,color=C,lw=0,zorder=3); ax.errorbar(0.45,y.mean(),yerr=y.std(ddof=1),fmt='o',color='k',ms=3,capsize=2,elinewidth=0.7)
ax.axhline(6.06,color='0.5',ls='--',lw=0.7); ax.text(-0.48,6.25,'MLH1 foci, 6.06',fontsize=5.2,color='0.4',va='bottom',ha='left')
ax.set_xlim(-0.5,1.1); ax.set_ylim(0,10.5); ax.set_xticks([]); ax.set_ylabel('HEI10 foci per nucleus'); ax.spines['bottom'].set_visible(False)
ax.text(0.45,y.mean()-y.std(ddof=1)-0.5,f'{y.mean():.1f} ± {y.std(ddof=1):.1f}',fontsize=5.4,ha='center',va='top')
fig.text(1/W,1-1.5/H,'a',fontsize=9,fontweight='bold',va='top')
ax=ax_mm(62,6,52,38); b=np.arange(-0.5,r.max()+1.5)
ax.hist(r,bins=b,color='0.75',edgecolor='white',lw=0.3); ax.axvline(obs,color=C,lw=1.2)
ax.text(obs+0.3,ax.get_ylim()[1]*0.95,f'observed: {obs}',color=C,fontsize=5.8,va='top')
ax.text(0.98,0.95,f'random placement\nmean {r.mean():.1f} (95% range {int(np.percentile(r,2.5))}-{int(np.percentile(r,97.5))})\nP < 0.001',transform=ax.transAxes,ha='right',va='top',fontsize=5.6)
ax.set_xlabel('SC fragments carrying two or more HEI10 foci'); ax.set_ylabel('Simulations')
fig.text(51/W,1-1.5/H,'b',fontsize=9,fontweight='bold',va='top')
for e in ('pdf','svg','png'): fig.savefig(f'Response_Fig_5_HEI10_foci.{e}',dpi=600 if e=='png' else None)
t = open('Response_Fig_5_HEI10_foci.svg').read().replace("font-family: 'Arial', 'Liberation Sans'", "font-family: 'Arial'"); open('Response_Fig_5_HEI10_foci.svg', 'w').write(t)
