"""Dry run of scoring, no dataset IO."""
from pathlib import Path
import os,sys,tempfile,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import panel_suite as suite
import panel_score as sc
class TestInterface(unittest.TestCase):
 def test_counts(self):
  n=dict(LandCover=120,Mass=90,LoveDA=120,DeepEarthMY=112)
  self.assertEqual(sum(2*len(i)*r*len(c) for s in n for k in suite.FAMILIES for _,i,c,r,*_ in suite.groups(s,k,n[s])),20344)
 def test_product(self):
  if not (sc.boxmax.HAS_NATIVE and sc.softbox.HAS_NATIVE):self.skipTest('native Linux run')
  rng=np.random.default_rng(107)
  maps=rng.integers(0,2,(28,128,128),dtype='uint8')
  y=maps[22].copy();y[:10]=255
  q=sc.evaluate((7,maps,y,2,500774,1,('mode3','noise64'),True,False,None,None))
  with tempfile.TemporaryDirectory() as tmp:
   file=Path(tmp)/'test.npz';self.assertEqual(sc.save([q],file),4)
   with np.load(file,allow_pickle=False) as j:
    self.assertEqual(j['scores'].shape,(4,56,20))
    self.assertEqual(j['methods'][0],'F')
    self.assertEqual(j['case'][2],'noise64')
    self.assertTrue(np.array_equal(j['route'][0],j['route'][1]))
    self.assertEqual(j['ranks'][0,0],1)
    self.assertTrue(j['iou'][0,0]>.65)
    self.assertTrue(np.all((j['ranks']<=20)&(j['ranks']>=1)))
if __name__=='__main__':unittest.main()
