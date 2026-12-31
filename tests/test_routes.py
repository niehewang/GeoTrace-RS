import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from routes import draw,compose,preservation
from witness import prepare
from shared_windows import compare
import numpy as np,unittest
class TestRoutes(unittest.TestCase):
 def test_fixed_first(self):
  for i in range(442):
   self.assertEqual(draw(i,1),draw(i,2)[:1])
 def test_same_decision(self):
  maps=np.zeros((28,128,128),'uint8');maps[:20]=1
  for r in draw(84):
   for case in ('direct','mode3','mode7','mode9','separate','thin','notched','complex','plain','noise256','regular','shift2','resample','twice','edge','side18','oval'):
    x,m=compose(maps,r,case,2,True)
    z,v=compose(maps,r,case,2,False)
    assert np.array_equal(m,v) and m.any() and x.dtype==np.uint8 and x.shape==m.shape
    if case=='direct':assert np.array_equal(m,x)
    if case=='separate':assert m.sum()==2*26**2
    if case=='regular':assert z.sum()==256
    if case=='side18':assert m.sum()==324
 def test_edits(self):
  f=np.zeros((20,8,8),dtype='uint8'); g=f[0].copy()
  q=[0,0,8,8]
  assert preservation(f,g,0,q,2)==1
  f[1,0,:]=1
  self.assertAlmostEqual(preservation(f,g,0,q,2),(63/64)**8)
  self.assertAlmostEqual(preservation(f,g,0,q,3),(127/128)**8)
  g[1,:]=1;f[1,1,:]=2
  self.assertAlmostEqual(preservation(f,g,0,q,3),(127/128)**16)
 def test_void(self):
  rng=np.random.default_rng(3)
  f=rng.integers(0,3,(4,24,24),dtype='uint8');g=f[0];bank=prepare(f,3,(1,3))
  a=compare(bank,g,np.full_like(g,255),3,map_only_full=True)
  b=compare(bank,g,g*0,3,map_only_full=True)
  for key in a:
   if key.replace('Shared-','').replace('Z-','') in ('AKH','SAC-source','FBI3070','EC'):
    assert np.all(a[key][0]==-100) and not a[key][1].any()
   else:
    for x,y in zip(a[key],b[key]):assert np.allclose(x,y)
if __name__=='__main__':unittest.main()
