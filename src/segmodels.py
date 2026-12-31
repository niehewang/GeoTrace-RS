"""Dense decoder bank using read-only ImageNet encoders. All seeds use identical training chips."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch,torchvision
from torch import nn
import torch.nn.functional as F

ARCHIVE=Path("assets") / "weights"
WEIGHTS={
    'R50':('resnet50-11ad3fa6.pth','11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca'),
    'CNX':('convnext_tiny-983f1562.pth','983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d')}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()

def load_encoder(name,root=ARCHIVE):
    file,digest=WEIGHTS[name]
    assert sha(root/file)==digest
    net={'R50':torchvision.models.resnet50,'CNX':torchvision.models.convnext_tiny}[name](weights=None)
    net.load_state_dict(torch.load(root/file,map_location='cpu',weights_only=True))
    return net.eval().cuda()

@torch.no_grad()
def encode(batch,net,name):
    a=torch.as_tensor(batch,device='cuda').permute(0,3,1,2).float()/255.
    a=(a-a.new_tensor([.485,.456,.406])[None,:,None,None])/a.new_tensor([.229,.224,.225])[None,:,None,None]
    if name=='R50':
        u=net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(a)))));v=net.layer2(u);w=net.layer3(v)
    elif name=='CNX':
        u=net.features[0:2](a);v=net.features[2:4](u);w=net.features[4:6](v)
    else:raise ValueError(name)
    r=torch.cat([F.normalize(F.interpolate(t,size=64,mode='bilinear',align_corners=False),dim=1) for t in [u,v,w]],1)
    return r.to(dtype=torch.float16)

def decoder(in_dim,classes):
    return nn.Sequential(nn.Conv2d(in_dim,64,1,bias=False),nn.BatchNorm2d(64),nn.ReLU(),nn.Dropout2d(.15),
             nn.Conv2d(64,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU(),nn.Conv2d(32,classes,1)).cuda()

def train(feats,y,n,classes,seed,epochs,batch=16):
    torch.manual_seed(seed)
    model=decoder(feats.shape[1],classes)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.00035)
    counts=torch.bincount(y[:n].reshape(-1),minlength=256)[:classes].float()
    assert counts.min()>0
    weight=(counts.max()/counts).sqrt().clamp(max=5.)
    curve=[]
    for ep in range(epochs):
        total=torch.zeros(1,device='cuda')
        for b in torch.randperm(n,device='cuda').split(batch):
            logits=F.interpolate(model(feats[b].float()),size=y.shape[-2:],mode='bilinear',align_corners=False)
            loss=F.cross_entropy(logits,y[b],weight=weight,ignore_index=255,reduction='sum')/weight[y[b].clamp(max=classes-1)].masked_fill(y[b]==255,0).sum().clamp(min=1)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();total+=loss.detach()*len(b)
        lr.step()
        curve.append(float(total/n))
    assert np.isfinite(curve).all()
    return model.eval(),curve
@torch.no_grad()
def predict(model,feats,batch=16):
    result=[]
    for b in feats.split(batch):
        z=F.interpolate(model(b.float()),size=128,mode='bilinear',align_corners=False)
        assert torch.isfinite(z).all()
        result.append(z.argmax(1).byte().cpu().numpy())
    return np.concatenate(result)
def utility(pred,y,C):
    keep=y!=255
    matrix=np.bincount(y[keep].astype(int)*C+pred[keep],minlength=C*C).reshape(C,C)
    common=np.diag(matrix)
    union=matrix.sum(0)+matrix.sum(1)-common
    return dict(confusion=matrix.tolist(),miou=float((common[union>0]/union[union>0]).mean()),accuracy=float(common.sum()/matrix.sum()))
