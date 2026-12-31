"""Matched subset of first routes. Both methods include misses in the denominator."""
from figure_style import *
names={'LandCover':'LandCover.ai','Mass':'Massachusetts','DeepEarthMY':'DeepEarthMY','LoveDA':'LoveDA'}
levels=[('params','mode3',0),('change','noise256',1),('params','noise64',4),('change','noise16',16)]
methods=[('F','Allow unsupported labels',TEAL,'#B2E5D9','/////'),
         ('D','Require exact matches',ORANGE,'#FFD8B9','\\\\\\\\')]
def draw(source,dest,partial=False):
 raw=read(source)
 src={(row['dataset'],row['method'],row['group'],row['case']):row for row in raw
        if row['dataset'] in names and row['bank']=='R50' and row['method'] in ['F','D'] and (row['group'],row['case']) in [a[:2] for a in levels]}
 ds=[name for name in names if any(k[0]==name for k in src)]
 assert partial or len(ds)==4
 assert len(src)==len(ds)*8
 arr=[];fig,axs=make(258 if len(ds)==2 else 516,129,len(ds))
 fig.subplots_adjust(left=.162 if len(ds)==2 else .081,right=.994,top=.754,bottom=.235,wspace=.115)
 for j,dsid in enumerate(ds):
    ax=axs[j]
    for mi,(method,title,col,fill,hatch) in enumerate(methods):
        ix=np.arange(4)+(mi-.5)*.382
        y=[]
        for group,case,x in levels:
            q=src[dsid,method,group,case]
            y.append(float(q['gIoU']));assert q['uses_truth']=='0'
            assert int(q['pairs'])=={'Mass':30,'DeepEarthMY':28,'LoveDA':30,'LandCover':40}[dsid]
            arr.append(dict(dataset=dsid,bank='R50',group=group,case=case,pairs=q['pairs'],uses_truth=0,
                            method=method,rate=x/256,gIoU=q['gIoU']))
        objects=ax.bar(ix,y,.348,label=title,color=fill,edgecolor=col,linewidth=.76,hatch=hatch,zorder=2)
        assert np.array_equal([b.get_height() for b in objects],y)
    ax.set_xlim(-.55,3.55);ax.set_ylim(0,1)
    ax.set_xticks([0,1,2,3],['0','1','4','16'])
    ax.tick_params(axis='x',length=0,pad=2.1,top=False)
    number_axis(ax,[0,.25,.5,.75,1.0],perc=True)
    if j==0:ax.set_ylabel('Gated IoU',labelpad=2.5)
    else:ax.tick_params(labelleft=False)
    ax.set_title(names[dsid],pad=3.4)
 fig.text(.535,.036,'Expected replacements per 256 label pixels',ha='center',size=9.7)
 handles,labels=axs[0].get_legend_handles_labels()
 fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.51,1.014),ncol=2,
            borderaxespad=.19,handlelength=1.55,columnspacing=1.34)
 final(fig,dest,arr,dict(endpoint='Mean of IoU times the prespecified rank-one indicator',ordered_datasets=ds,
                        primary=False,source=sha(source),partial=partial))
if __name__=='__main__':draw(sys.argv[1],sys.argv[2],partial='--partial' in sys.argv)
