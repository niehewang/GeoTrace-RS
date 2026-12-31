"""Paired spatial-scale response, plotted only from registered side-length subsets."""
from figure_style import *
names={'LandCover':'LandCover.ai','Mass':'Massachusetts','DeepEarthMY':'DeepEarthMY','LoveDA':'LoveDA'}
methods=[('F','GeoTrace',TEAL,'o','-'),('binarycos','Residual cosine',BLUE,'^',(0,(4,1.7))),
         ('area_exact','Largest match',ORANGE,'s',(0,(5,1.4,1,1.4))),
         ('Grid-Z-ModelDiff-natural','ModelDiff (grid, Z)',PLUM,'D',(0,(1.1,1.4)))]
sides=[12,18,24,32,48,64]
def draw(source,dest,partial=False):
 rows=read(source)
 chosen=[r for r in rows if r['bank']=='R50' and r['group']=='size' and r['dataset'] in names and r['method'] in {m[0] for m in methods}]
 ds=[n for n in names if any(r['dataset']==n for r in chosen)]
 assert len(ds)==4 or partial
 assert len(chosen)==len(sides)*len(ds)*len(methods)
 arr=[];fig,axs=make(258 if len(ds)==2 else 516,153 if len(ds)==2 else 141,len(ds))
 fig.subplots_adjust(left=.166 if len(ds)==2 else .083,right=.985,top=.688 if len(ds)==2 else .755,bottom=.235,wspace=.115)
 for j,dsid in enumerate(ds):
    ax=axs[j]
    for mi,(method,title,color,marker,style) in enumerate(methods):
        group=[q for q in chosen if q['dataset']==dsid and q['method']==method]
        by={int(q['case'][4:]):q for q in group}
        assert set(by)==set(sides)
        ys=[float(by[x]['gIoU']) for x in sides]
        assert all(0<=v<=1 for v in ys)
        for x,y in zip(sides,ys):
            q=by[x];n=int(q['pairs'])
            assert q['uses_truth']=='0' and n=={'Mass':30,'DeepEarthMY':28,'LoveDA':30,'LandCover':40}[dsid]
            arr.append(dict(dataset=dsid,bank='R50',group='size',method=method,case=q['case'],pairs=n,uses_truth=0,gIoU=q['gIoU']))
        obj,=ax.plot(sides,ys,linestyle=style,color=color,marker=marker,markeredgecolor=color,
                    markeredgewidth=.85,markerfacecolor='white' if mi else color,label=title,
                    zorder=5-mi,linewidth=1.55 if mi==0 else 1.12,markersize=4 if mi==0 else 3.8)
        assert np.array_equal(obj.get_ydata(),ys) and np.array_equal(obj.get_xdata(),sides)
    ax.set_xlim(9,67)
    ax.set_ylim(-.043,1.02)
    ax.set_xticks([12,24,32,48,64],['12','24','32','48','64'])
    number_axis(ax,[0,.25,.5,.75,1.0],perc=True)
    if j==0:ax.set_ylabel('Gated IoU',labelpad=2.2)
    else:ax.tick_params(labelleft=False)
    ax.set_title(names[dsid],pad=3.3)
 fig.text(.532,.029,'Side length of the inserted square (label pixels)',ha='center',size=9.75)
 handles,labels=axs[0].get_legend_handles_labels()
 fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.532,1.014),ncol=4 if len(ds)==4 else 2,
            borderaxespad=.25,handlelength=2.16,columnspacing=1.35)
 final(fig,dest,arr,dict(endpoint='Mean of IoU times the prespecified rank-one indicator',ordered_datasets=ds,
                        primary=False,source=sha(source),partial=partial))
if __name__=='__main__':
 draw(sys.argv[1],sys.argv[2],partial='--partial' in sys.argv)
