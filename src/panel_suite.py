"""Group jobs for registered sources. Each output preserves all scores and hard products."""
import os,sys,time,hashlib,json
import numpy as np
from pathlib import Path
from multiprocessing import get_context
import panel_score
CODES={'LandCover':0,'Mass':1,'DeepEarthMY':2,'LoveDA':3}
CLASSES={'LandCover':5,'Mass':2,'DeepEarthMY':7,'LoveDA':7}
FAMILIES=('R50','Repeat','CNX','UNet')
BASE=('mode3','noise64')
PRIMARY=('direct','mode3','noise64','mode7')
SHAPE=('notched','thin','oval','edge','separate','complex','plain')
CHANGE=('noise256','noise16','regular','shift1','shift2','mode5','mode9','resample','twice')
SIZES=('side12','side18','side24','side32','side48','side64')
def checksum(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def available(folder):
 return (folder/'complete.json').is_file()
def panel(folder):
 meta=json.loads((folder/'complete.json').read_text())
 assert checksum(folder/'maps.npz')==meta['maps']
 return np.load(folder/'maps.npz')['maps']
def sample(name,count):
 # Fixed stride in dataset order. The subset can favor one part of a scene.
 step={'LandCover':3,'Mass':3,'DeepEarthMY':4,'LoveDA':4}[name]
 return list(range(0,count,step))
def groups(name,kind,count):
 full=range(count)
 sub=sample(name,count)
 if kind=='R50':
  yield 'primary',full,PRIMARY,2,True,False
  yield 'shape',sub,SHAPE,1,False,False
  yield 'change',sub,CHANGE,1,False,False
  yield 'size',sub,SIZES,1,False,False
  yield 'params',sub,('mode3','noise64'),1,False,True
  yield 'natural',range(100),('mode3',),1,False,False
 else:
  yield 'base',full,BASE,1,False,False
  if kind in ('CNX','UNet'):
   yield 'host',sub,('mode3','noise64'),1,False,False

def loop(pool,folder,kind,workers=6):
 name=folder.name;c=CLASSES[name]
 y=np.load(folder/'target.npz')['y']
 maps=panel(folder/kind)
 assert maps.shape==(28,len(y),128,128) and y.dtype==maps.dtype==np.uint8
 dest=folder/kind/'scores'
 dest.mkdir(exist_ok=False)
 seed=150000+CODES[name]*1000
 info=[]
 for name2,indices,cases,replicas,rich,sweep in groups(name,kind,len(y)):
  start=time.time()
  select=maps;lab=y;outside=None
  if name2=='natural':
   select=np.load(folder/kind/'outside.npz')['maps']
   lab=np.zeros((100,128,128),'uint8')+255
  if name2=='host':
   # Swap only the background/external sources. No in-bank background.
   select=panel(folder/'R50')
   select[20:]=maps[20:]
  indices=list(indices);count=0;files={}
  for i in range(0,len(indices),workers*2):
   seq=indices[i:i+workers*2]
   items=[(j,select[:,j],lab[j],c,seed+j,replicas,cases,rich,sweep,None,None) for j in seq]
   rows=pool.map(panel_score.evaluate,items,chunksize=1)
   path=dest/(name2+f'_{i:03d}.npz')
   count+=panel_score.save(rows,path);files[path.name]=checksum(path)
   print(time.strftime('%F %T'),name,kind,name2,'rows',count,flush=True)
  assert count==len(indices)*2*replicas*len(cases)
  info.append(dict(group=name2,rows=count,indices=indices,seed=seed,replicas=replicas,
                   cases=cases,hashes=files,elapsed=time.time()-start))
 (dest/'complete.json').write_text(json.dumps(info))
def run(folder,kind,workers):
 with get_context('spawn').Pool(workers) as pool:
  loop(pool,Path(folder),kind,workers)
if __name__=='__main__':
 run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
