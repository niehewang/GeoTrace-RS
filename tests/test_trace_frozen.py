import numpy as np,sys,unittest,importlib.util
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'src'
sys.path.insert(0,str(root))
spec=importlib.util.spec_from_file_location('tracescore',root/'trace.py')
alg=importlib.util.module_from_spec(spec);spec.loader.exec_module(alg)
class TestFrozen(unittest.TestCase):
 def test_fixed_unsupported_loss(self):
  g=np.zeros((24,24),'uint8')
  f=np.zeros((20,24,24),'uint8')
  for a in (-5,-4,4,5):
   for b in (-5,5):f[6:,11+a,11+b]=1
  x=alg.trace([(1,f)],g)['F'][0][0]
  g[11,11]=2
  y=alg.trace([(1,f)],g)['F'][0][0]
  self.assertAlmostEqual(x-y,35/51,places=10)
 def test_equal(self):
  g=np.zeros((24,24),'uint8');f=np.zeros((20,24,24),'uint8')
  e,n,d,a=alg.field(f,g)
  assert not d.any() and np.all(a==1)
  self.assertFalse(alg.trace([(1,f)],g)['F'][0].any())
 def test_edges(self):
  rng=np.random.default_rng(58)
  f=rng.integers(0,3,(20,15,14),dtype='uint8')
  g=rng.integers(0,4,(15,14),dtype='uint8')
  eq,n,d,a=alg.field(f,g)
  for i,j in np.ndindex(g.shape):
   self.assertAlmostEqual(a[i,j],1+d[max(0,i-5):i+6,max(0,j-5):j+6].sum(),places=9)
 def test_sparse(self):
  g=np.ones((12,12),'uint8');f=np.zeros((20,12,12),'uint8')
  f[0,4,7]=1
  scores=alg.trace([(1,f)],g,('D',))
  self.assertTrue(scores['F'][0][0]>0)
  self.assertTrue((scores['F'][1][0]==[4,7,5,8]).all())
  self.assertFalse(scores['D'][0].any())
if __name__=='__main__':unittest.main()
