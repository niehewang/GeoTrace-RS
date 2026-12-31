import numpy as np
from scipy.ndimage import uniform_filter
from scan import evidence
import boxmax, softbox
from witness import extend
def weights(f,g):
 eq=f==g
 count=eq.sum(0)
 d=(len(f)-count)/len(f)
 surprise=np.log(len(f)/np.maximum(count,1))
 diff=(count<len(f)).astype('float64')
 def smooth(z):return 1+np.maximum(0,121*uniform_filter(z,size=11,mode='constant'))
 density=smooth(d)
 return eq,count,[surprise,diff,d,d/density,diff/smooth(diff)],density

def candidates(bank,g,oracle=None,soft=True):
 m,h,w=bank[0][1].shape
 result={}
 def add(key,s,a,b,k):
  if key not in result:
   result[key]=(np.zeros(m),np.zeros((m,4),dtype=int),np.zeros((m,4),dtype=int),np.ones(m,dtype=int))
  v,A,B,K=result[key]
  change=s>v+1e-8;v[change]=s[change]
  A[change]=extend(a,k,h,w)[change];B[change]=extend(b,k,h,w)[change];K[change]=k
 for k,f in bank:
  eq,count,ww,density=weights(f,g)
  for key,weight in zip('ABCDEF',ww+[np.where(count>0,ww[3],0.)]):
   mask=eq if key!='F' else eq|(count==0)
   s,b,a=boxmax.best(mask,weight,8)
   add(key,s,a,b,k)
   if oracle==k:add('op-'+key,s,a,b,k)
  if soft:
   q=evidence(f,g)
   for key,field in [('G',q),('H',q/density),('I',eq-.98)]:
    s,b=softbox.best(field,8)
    add(key,s,b,b,k)
 return result
