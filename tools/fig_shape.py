"""Shape diagnostic on actual routed masks. Recover all F scores, grid-aligned signed errors."""
from figure_style import *
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
cases=dict(notched='Notch',oval='Ellipse',thin='Thin strip',edge='Top edge',separate='Two sites',complex='Busy host',plain='Plain host')
def transform(f,bb):
    # Output coordinates (u,v) each span [-.25,1.25) relative to the true bounding box
    # in each axis. All indices are sampled at the continuous center of each bin.
    a,b,c,d=bb
    points=(np.arange(144)+.5)/96-.25
    yy=np.floor(a+(c-a)*points).astype(int)
    xx=np.floor(b+(d-b)*points).astype(int)
    return np.pad(f,32)[np.ix_(yy+32,xx+32)]
def collect(path):
    raw=[];info={};out=[];examples={};manifest={}
    for d,n in [('LandCover',40),('Mass',30),('DeepEarthMY',28),('LoveDA',30)]:
        s=path/d/'R50/scores'
        if not s.exists():continue
        groups=json.loads((s/'complete.json').read_text())
        g=next(gr for gr in groups if gr['group']=='shape')
        assert len(g['indices'])==n and set(g['cases'])==set(cases)
        for file,ref in g['hashes'].items():
            assert sha(s/file)==ref
            manifest[d+'/'+file]=ref
            with np.load(s/file) as x:
                assert x['methods'][0]=='F'
                data={k:x[k] for k in ['index','case','loc','op','ranks','mask','reuse','rep','route','scores','iou']}
            for k in np.flatnonzero(data['reuse']):
                i=int(data['index'][k]);case=str(data['case'][k])
                assert not data['rep'][k]
                m=np.unpackbits(data['mask'][k]).reshape(128,128).astype(bool)
                y,x=np.where(m); bb=(y.min(),x.min(),y.max()+1,x.max()+1)
                a,b,c,e=data['loc'][k,0]
                p=np.zeros_like(m);p[a:c,b:e]=True
                src=data['route'][k,0]
                scores=data['scores'][k,0]
                rank=int(sum(scores>=scores[src]-1e-8))
                iou=float((p&m).sum()/(p|m).sum())
                assert rank==data['ranks'][k,0] and abs(iou-data['iou'][k,0])<1e-12
                est=p if rank==1 else np.zeros_like(p)
                residual=transform(est.astype(float)-m,bb)
                if d=='DeepEarthMY' and i==0:examples[case]=(m,est)
                raw.append(dict(dataset=d,case=case,index=i,source=src,truthbox=list(map(int,bb)),box=list(map(int,[a,b,c,e])),
                           rank=rank,IoU=iou,gIoU=iou*(rank==1),file=file,row=int(k),hash=ref))
                info.setdefault((case,d),[]).append(residual)
        assert all(len(info[(t,d)])==n for t in cases)
    ds=sorted(set(q['dataset'] for q in raw))
    vis=path/'DeepEarthMY/visual.npz';manifest['visual.npz']=sha(vis)
    with np.load(vis) as a:
        assert a['index'][0]==0
        rgb=a['rgb'][0]
    assert len(examples)==len(cases)
    for t in cases:
        out.append(np.mean([np.mean(info[t,d],axis=0) for d in ds],axis=0))
    return ds,raw,rgb,examples,np.stack(out),manifest

def borders(mask):
    v=np.pad(mask.astype(int),1)
    y,x=np.where(np.diff(v,axis=0)!=0)
    b=[[(j-1,i),(j,i)] for i,j in zip(y,x)]
    y,x=np.where(np.diff(v,axis=1)!=0)
    return b+[[(j,i-1),(j,i)] for i,j in zip(y,x)]

def draw(source,dest,partial=False):
    ds,rows,rgb,examples,err,manifest=collect(Path(source))
    assert partial or len(ds)==4
    assert np.all(abs(err)<=1)
    # Save per-cell inputs for verification
    np.save(Path(dest).with_suffix('.npy'),err)
    cmap=LinearSegmentedColormap.from_list('overlap',['#9D3809','#E06B31','#FFBF75','#FFFDF9','#95D1DB','#287CAF','#0B3267'],N=513)
    fig=plt.figure(figsize=(516/72,190/72))
    step=74.0;size=71.4;gold='#FFC527'
    def text(x,y,s,b=False,fontsize=9.25,**kwargs):
        fig.text(x/516,1-y/190,s,va='center',ha='center',weight='bold' if b else 'normal',size=fontsize,**kwargs)
    def get_axes(x,y):
        ax=fig.add_axes((x/516,1-(y+size)/190,size/516,size/190))
        ax.set_xticks([]);ax.set_yticks([])
        for s in ax.spines.values():s.set_linewidth(.38)
        return ax
    for j,(t,n) in enumerate(cases.items()):
        x=.35+j*step
        text(x+size/2,5.9,n,True,9.7)
        m,est=examples[t]
        ax=get_axes(x,14.3)
        ax.imshow(rgb,interpolation='nearest',origin='upper',extent=(0,128,128,0))
        ax.add_collection(LineCollection(borders(m),linewidths=1.8,colors=NAVY))
        ax.add_collection(LineCollection(borders(m),linewidths=1.04,colors='white'))
        if est.any():
            yy,xx=np.where(est)
            rect=Rectangle((xx.min(),yy.min()),np.ptp(xx)+1,np.ptp(yy)+1,fill=False,ec=gold,lw=1.18,zorder=7,linestyle=(0,(3.3,1.8)),path_effects=[withStroke(linewidth=1.95,foreground=NAVY)])
            ax.add_patch(rect)
        ax.set_xlim(0,128);ax.set_ylim(128,0)
        ax=get_axes(x,88.4)
        image=ax.imshow(err[j],cmap=cmap,vmin=-1,vmax=1,origin='upper',interpolation='nearest')
        assert np.array_equal(image.get_array().data,err[j])
        ax.add_patch(Rectangle((23.5,23.5),96,96,fill=False,lw=.61,ec=NAVY,linestyle=(0,(2.2,1.9))))
    handles=[Line2D([],[],color='white',lw=1.1,path_effects=[withStroke(linewidth=2.1,foreground=NAVY)]),
             Line2D([],[],color='#D38C00',lw=1.5,dashes=(3.3,1.8)),
             Line2D([],[],color=NAVY,lw=.76,dashes=(2.2,1.9))]
    fig.legend(handles,['True mask','Estimate','Normalized extent'],loc='lower left',bbox_to_anchor=(0,.023),ncol=3,
             handlelength=1.38,columnspacing=1.12,borderaxespad=.12)
    bar=fig.colorbar(image,cax=fig.add_axes([.52,.085,.44,.039]),orientation='horizontal')
    bar.set_ticks([-1,-.5,0,.5,1],labels=['-1.0','-0.5','0','0.5','1.0'])
    bar.ax.tick_params(length=1.8,pad=1.2)
    text(242,178,'Error',True,9.55)
    final(fig,dest,rows,dict(inputs=manifest,error_sha=sha(Path(dest).with_suffix('.npy')),cases=list(cases),datasets=ds,
             definition='Estimation indicator minus truth, zero-padded, centered within bounding box, equally weighted by data set',
             sample='DeepEarthMY index 0, first of the shape subset. v2 DOI 10.5281/zenodo.14242124',partial=partial))
if __name__=='__main__':draw(*sys.argv[1:3],partial='--partial' in sys.argv)
