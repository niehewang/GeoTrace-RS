"""Unselected geographic gallery. Uses the seven fixed first chips and paired routes."""
from figure_style import *
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from matplotlib.colors import to_rgb
def pal(cols):return np.rint(np.array([to_rgb(c) for c in cols])*255).astype('uint8')
MAP=pal(['#D6CFBB','#C55D3F','#FFFBEA','#387CA3','#468366','#CCA467','#92B77A'])
KEY=pal(['#FAFCFD','#FFA51D','#00867A','#455771'])
GOLD='#FFC527'
def draw(source,dest,partial=False):
 data=np.load(source)
 n=7
 assert data['sample'].tolist()==list(range(0,112,16)) and np.all(data['role']=='noise64') and np.all(data['rep']==0)
 unit=73.75; gap=2.2
 step=unit+gap
 left=59.4; w=516;h=7*step+35
 fig=plt.figure(figsize=(w/72,h/72))
 def text(x,y,s,sz=9.5,bold=False,col=NAVY):
    fig.text(x/w,1-y/h,s,color=col,size=sz,ha='center',va='center',weight='bold' if bold else 'normal')
 def box(ax,b,truth):
    y,x,r,c=b
    q=Rectangle((x,y),c-x,r-y,fill=False,edgecolor='white' if truth else GOLD,
          linewidth=.95 if truth else 1.22,linestyle=(0,(3.15,1.65)) if truth else '-',
          path_effects=[withStroke(linewidth=1.87 if truth else 2.22,foreground=NAVY)],clip_on=True)
    ax.add_patch(q)
    assert np.allclose(q.get_bbox().extents,[x,y,c,r])
 titles=['Image','Nominee','Delivered','Evidence','GeoTrace','Strict']
 for j,t in enumerate(titles):text(left+j*step+unit/2,6.6,t,10.2,True)
 arr=[]
 for i in range(n):
    y=15.0+i*step
    text(left/2-1.7,y+16,str(data['state'][i]),9.4,True)
    text(left/2-1.7,y+29,'k* = '+str(data['k'][i]),9.25)
    im=data['image'][i];rgb=[im,MAP[data['source'][i]],MAP[data['product'][i]],KEY[data['field'][i]],im,im]
    ref=data['ref'][i]
    for j,arrimg in enumerate(rgb):
        x=left+step*j
        ax=fig.add_axes((x/w,1-(y+unit)/h,unit/w,unit/h))
        ax.set_xticks([]);ax.set_yticks([])
        ax.imshow(arrimg,interpolation='nearest',origin='upper',extent=(0,128,128,0))
        ax.set_xlim(0,128);ax.set_ylim(128,0)
        for s in ax.spines.values():s.set_linewidth(.39)
        if j in (0,3):box(ax,ref,True)
        if j in (4,5):
            k=j-4;accept=data['ranks'][i,k]==1
            if accept:box(ax,data['pred'][i,k],False)
            # A missed decision displays the unmarked scene.
            value=f"{data['iou'][i,k]:.2f}" if accept else 'miss'
            name=('F','D')[k];color=(TEAL,ORANGE)[k]
            text(left/2-1.7,y+46+k*12,name+'  '+value,9.3,True,color)
    d={'state':data['state'][i],'sample':data['sample'][i],'chip':data['uid'][i],'case':'noise64','role':'first','kernel':data['k'][i],
         'region':data['ref'][i].tolist(),'F_box':data['pred'][i,0].tolist(),'D_box':data['pred'][i,1].tolist(),
         'F_rank':data['ranks'][i,0],'D_rank':data['ranks'][i,1],'F_IoU':data['iou'][i,0],'D_IoU':data['iou'][i,1]}
    arr.append(d)
 keys=[Rectangle((0,0),1,1,color=c) for c in ['#00867A','#FFA51D','#455771']]
 keys.insert(0,Rectangle((0,0),1,1,facecolor='#FAFCFD',edgecolor='#798997',linewidth=.65))
 keys.extend([Line2D([],[],color=NAVY,dashes=(3,1.6),linewidth=1.15), Line2D([],[],color='#DA9400',linewidth=1.8)])
 fig.legend(keys,['Unanimous','Match','Unsupported','Blocked','True region','Estimate'],loc='lower center',
            bbox_to_anchor=(.5,-.002),borderaxespad=.13,handlelength=1.54,ncol=6,columnspacing=1.42)
 final(fig,dest,arr,dict(dataset='DeepEarthMY',selection='First sample in every held-out state. First assigned source.',
                           SHA256=sha(source),rgb='512 px resampled aerial images',labels='128x128',source_license='CC BY 4.0, Zenodo 14242124'))
if __name__=='__main__':draw(*sys.argv[1:3])
