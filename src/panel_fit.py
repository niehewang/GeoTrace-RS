"""Emit complete, separately verifiable model panels and image metadata."""
from pathlib import Path
import io,os,time,json,hashlib,sys,tarfile
import numpy as np,torch
from PIL import Image
import segmodels as seg,small_unet as unet,holdout_data as hd
from routes import draw
NATURAL='f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c'
def log(*a):print(time.strftime('%F %T'),*a,flush=True)
def emit(path,data):
 tmp=path.with_suffix('.json.tmp')
 tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf8');tmp.replace(path)
def natural(path,count=100):
 """One deterministically sampled image for each of 100 prespecified ImageNetV2 categories."""
 assert seg.sha(path)==NATURAL
 with tarfile.open(path) as tf:
  by={i:[] for i in range(1000)}
  for m in tf:
   if not m.isfile():continue
   assert m.name.endswith('.jpeg') and m.size<50*1024**2
   by[int(Path(m.name).parent.name)].append(m.name)
  assert all(len(x)==10 for x in by.values()) and count==100
  keep={sorted(by[i])[0] for i in range(0,1000,10)}
 rgb={}
 with tarfile.open(path,'r|*') as tf:
  for m in tf:
   if m.name not in keep:continue
   with Image.open(io.BytesIO(tf.extractfile(m).read()),formats=('JPEG','PNG')) as im:
    rgb[m.name]=np.asarray(im.convert('RGB').resize((512,512),Image.Resampling.BILINEAR))
 assert len(rgb)==100
 return np.stack([rgb[v] for v in sorted(keep)]),sorted(keep)

def images(name,db,assets,dest):
 train,test=hd.protocol(name,db['records'])
 n=len(train)
 compact=lambda row:{k:v for k,v in row.items() if k!='record'}
 emit(dest/'roster.json',{'train':list(map(compact,train)),'test':list(map(compact,test))})
 X=np.empty((n+len(test),512,512,3),'uint8')
 Y=np.empty((n+len(test),128,128),'uint8')
 with hd.cached():
  for i,e in enumerate(train+test):
   X[i],Y[i]=hd.decode(e,assets)
   if i%100==0:log(name,'decoded',i)
 # First image per held-out geographic group, or an evenly spaced list for LoveDA.
 ix=np.unique([next(j for j,t in enumerate(test) if t['grouper']==g) for g in dict.fromkeys(t['grouper'] for t in test)])
 if len(ix)>16:ix=ix[np.linspace(0,len(ix)-1,16).astype(int)]
 np.savez_compressed(dest/'visual.npz',index=ix,rgb=X[n+ix])
 np.savez_compressed(dest/'target.npz',y=Y[n:])
 return X,Y,n

@torch.no_grad()
def encode(X,enc,weight_path):
 net=seg.load_encoder(enc,weight_path)
 count=len(X);dim={'R50':1792,'CNX':672}[enc]
 Z=torch.empty((count,dim,64,64),device='cuda',dtype=torch.float16)
 for i in range(0,count,10):
  Z[i:i+10]=seg.encode(X[i:i+10],net,enc)
  if i%200==0:log(enc,'encoded',i)
 return Z

def fit_bank(folder,name,X,Y,n,c,features,seed,kind,epochs):
 """Each panel gets a disjoint seed range, identical sample access, and 8 independent backgrounds."""
 out=folder/kind;out.mkdir()
 params=out/'weights';params.mkdir()
 stats=[];collection=[];natural_pred=[]
 if kind=='UNet':cache=unet.TrainingSet(X[:n],Y[:n],c)
 else:lab=torch.as_tensor(Y[:n],device='cuda').long()
 for i in range(28):
  first=time.perf_counter()
  if kind=='UNet':
   model,loss=cache.train(seed+i,epochs)
   prediction=unet.predict(model,X[n:])
  else:
   model,loss=seg.train(features[:n],lab,n,c,seed+i,epochs)
   prediction=seg.predict(model,features[n:len(X)])
   if len(features)>len(X):natural_pred.append(seg.predict(model,features[len(X):]))
  assert len(loss)==epochs and np.isfinite(loss).all()
  assert prediction.shape==Y[n:].shape and prediction.dtype==np.uint8 and prediction.max()<c
  info=seg.utility(prediction,Y[n:],c)
  duration=time.perf_counter()-first
  model_path=params/f'model{i:02d}.pt'
  torch.save(model.state_dict(),model_path)
  pred_path=params/f'pred{i:02d}.npz'
  np.savez_compressed(pred_path,pred=prediction)
  stats.append(dict(seed=seed+i,loss=loss,seconds=duration,**info,
             weights=seg.sha(model_path),pred=seg.sha(pred_path),params=sum(p.numel() for p in model.parameters())))
  emit(out/'quality.json',stats)
  collection.append(prediction)
  log(name,kind,'model',i+1,'seconds',round(duration,2))
  del model
 np.savez_compressed(out/'maps.npz',maps=collection)
 if natural_pred:
  assert len(natural_pred)==28
  np.savez_compressed(out/'outside.npz',maps=natural_pred)
 emit(out/'complete.json',dict(quality=seg.sha(out/'quality.json'),maps=seg.sha(out/'maps.npz'),kind=kind,
                             experiment=name,classes=c,train=n,test=len(X)-n,epochs=epochs,seed=seed))

def panels(name,db,assets,dest,classes,offset,natural_rgb,weight_path,kinds=('R50','Repeat','CNX','UNet')):
 dest.mkdir()
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 X,Y,n=images(name,db,assets,dest)
 assert set(np.unique(Y[:n]))-{255}==set(range(classes))
 if any(k in kinds for k in ('R50','Repeat')):
  raw=np.concatenate([X,natural_rgb]) if natural_rgb is not None else X
  Z=encode(raw,'R50',weight_path)
  del raw
  for j,kind in enumerate(('R50','Repeat')):
   if kind in kinds:
    fit_bank(dest,name,X,Y,n,classes,Z if j==0 else Z[:len(X)],offset+100*j,kind,10)
    yield kind
  del Z;torch.cuda.empty_cache()
 if 'CNX' in kinds:
  Z=encode(X,'CNX',weight_path)
  fit_bank(dest,name,X,Y,n,classes,Z,offset+200,'CNX',10)
  yield 'CNX'
  del Z;torch.cuda.empty_cache()
 if 'UNet' in kinds:
  fit_bank(dest,name,X,Y,n,classes,None,offset+300,'UNet',16)
  yield 'UNet'
  torch.cuda.empty_cache()
