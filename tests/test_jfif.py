from io import BytesIO
from zipfile import ZipFile
from PIL import Image,UnidentifiedImageError
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import maps_data as md
import unittest
class Jfif(unittest.TestCase):
 def test_jpeg_image_only(self):
  b=BytesIO()
  Image.new('RGB',(32,24),(40,48,60)).save(b,'JPEG')
  archive=BytesIO()
  with ZipFile(archive,'w') as z:z.writestr('x.png',b.getvalue())
  with ZipFile(archive,'r') as z:
   self.assertEqual(md._member(z,'x.png','DeepEarthMY',False).shape,(24,32,3))
   for name,is_mask in [('DeepEarthMY',True),('LoveDA',True),('LoveDA',False)]:
    with self.assertRaises(UnidentifiedImageError):md._member(z,'x.png',name,is_mask)
if __name__=='__main__':unittest.main()
