"""Bitwise source replacement diagnostic. Use archived primary mode-3 pairs, including ties."""
from figure_style import *
names={'LandCover':'LandCover.ai','Mass':'Massachusetts','DeepEarthMY':'DeepEarthMY','LoveDA':'LoveDA'}
cases=[('00','Neither','x',GRAY),('10','Reuse only','o',TEAL),('01','Control only','^',PLUM),('11','Both','s',ORANGE)]
def selected(source):
 def pick(r):return r['bank']=='R50' and r['group']=='primary' and r['case']=='mode3'
 return {(r['dataset'],int(r['index']),int(r['rep'])):r for r in read(source) if pick(r)}
def draw(source,dest,counter,partial=False):
 rt=selected(source);cf=selected(counter)
 assert set(rt)==set(cf)
 ds=[name for name in names if any(k[0]==name for k in rt)]
 assert partial or len(ds)==4
 arr=[];fig,axs=make(516,164,len(ds))
 fig.subplots_adjust(left=.075,right=.991,top=.733,bottom=.206,wspace=.131)
 for j,dsid in enumerate(ds):
    ax=axs[j];group=[]
    for key in sorted(k for k in rt if k[0]==dsid):
        r,c=rt[key],cf[key]
        for a,b in [('source','source'),('edit_seed','edit_seed'),('host','background'),('F_rank_pos','F_pos_rank'),('F_rank_neg','F_neg_rank')]:
            assert r[a]==c[b]
        x=int(c['changed']);y=float(r['F_IoU']);decision=c['F_pos']+c['F_neg']
        assert x==int(c['outside'])+int(c['inside']) and x>=0 and 0<=y<=1
        if not x:assert decision in ('00','11')
        group.append(dict(dataset=dsid,index=key[1],rep=key[2],source=r['source'],changed=x,IoU=y,detected_reuse=c['F_pos'],detected_control=c['F_neg'],decision=decision))
    assert len(group)=={'Mass':180,'DeepEarthMY':224,'LoveDA':240,'LandCover':240}[dsid]
    arr.extend(group)
    n=sum(r['changed']==0 for r in group)
    ax.axvspan(-.10,.146,color='#E3EAEF',lw=0,zorder=0)
    for lab,name,marker,col in cases:
        subset=[r for r in group if r['decision']==lab]
        xs=[np.log10(1+q['changed']) for q in subset];ys=[q['IoU'] for q in subset]
        kwargs=dict(c=col) if lab=='00' else dict(facecolors=col if lab=='10' else 'white',edgecolors='white' if lab=='10' else col)
        pts=ax.scatter(xs,ys,marker=marker,s={'00':10,'10':13,'01':23,'11':19}[lab],lw={'00':.7,'10':.3,'01':1,'11':.95}[lab],
                   label=name,**kwargs)
        assert np.allclose(pts.get_offsets(),np.column_stack((xs,ys)))
    ax.set_title(names[dsid],pad=16)
    ax.text(.5,1.026,f'{n} of {len(group)} identical',size=9.3,ha='center',va='bottom',transform=ax.transAxes)
    ax.set_xlim(-.105,3.23);ax.set_ylim(-.047,1.047)
    ticks=[0,3,15,63,511];ax.set_xticks(np.log10(np.array(ticks)+1),list(map(str,ticks)))
    assert max(q['changed'] for q in group)<1697
    number_axis(ax,[0,.25,.5,.75,1],perc=True)
    if j==0:ax.set_ylabel('Box IoU',labelpad=2)
    else:ax.tick_params(labelleft=False)
 fig.text(.532,.031,'Changed label pixels after source substitution (log scale for count + 1)',ha='center',size=9.75)
 hs,ls=axs[0].get_legend_handles_labels()
 fig.legend(hs,ls,loc='upper center',bbox_to_anchor=(.527,1.018),ncol=4,
           borderaxespad=.28,handlelength=1.12,columnspacing=1.6,markerscale=1.32)
 final(fig,dest,arr,dict(case='mode3',endpoint='Before decision, nominee box IoU under reuse versus full product pixel distance',
            ordered_datasets=ds,routes=sha(source),paired=sha(counter),partial=partial,exploratory=True))
if __name__=='__main__':draw(*sys.argv[1:4],partial='--partial' in sys.argv)
