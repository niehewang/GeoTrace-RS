"""Join mirror entries to frozen upstream central directories before pixel decoding."""
from pathlib import Path
import hashlib,sys,json,zipfile,time
import numpy as np
import maps_data as md
from verify_inputs import digest,log
ARCH={'LoveDA':'LoveMirror.zip','DeepEarthMY':'MYMirror.zip'}
OFFICIAL={'DeepEarthMY':'ac28fd0a84b3ecff39dbab986ca5d912500f6f3818341897186c05c3f351dd29',
          'LoveDA_Train':'cf0b287cc034a71261dcc403793a17b333c9d69a8b08e9c96ef942d7fdc19d1f',
          'LoveDA_Val':'d594ce59f96c656f5d692204639efbb891fa6af56f8998b31235deb96e4a1e1a'}
def physical(name,member):
 if name=='DeepEarthMY':return member
 if name=='LoveDA':
  split=member.split('/')[0]; assert split in ('Train','Val')
  return 'LoveDA/'+split+'/'+member
 raise KeyError(name)
def rows(name,assets,refs):
 out={};total=0;archive=ARCH[name]
 with zipfile.ZipFile(assets/archive) as z:
  members=set(z.namelist());assert len(members)==len(z.infolist())
  for orig in md._ARCHIVES[name]:
   ref=Path(orig).stem;p=refs/(ref+'.json')
   assert digest(p)==OFFICIAL[ref]
   for info in json.loads(p.read_text()):
    m=info['name']
    if not m.endswith('.png'): continue
    item=md._identify(name,orig,m);assert item is not None
    desc,role=item
    actual=physical(name,m);assert actual in members,actual
    record=z.getinfo(actual)
    assert [record.file_size,record.CRC]==[info['size'],info['crc32']],m
    pair=out.setdefault(desc['uid'],desc.copy())
    assert role not in pair and all(pair[k]==v for k,v in desc.items())
    pair[role]=m;pair['container']=archive;total+=1
 assert total==len(out)*2 and all('image' in x and 'mask' in x for x in out.values())
 log('matched against upstream name, size and CRC32',total)
 return sorted(out.values(),key=lambda x:(md._SPLIT_ORDER[x['split']],x['uid']))
def read(r,assets):
 if 'container' not in r:return md.read(r,assets)
 n=r['name'];assert ARCH[n]==r['container']
 for role in ('image','mask'):
  desc,t=md._identify(n,r['archive'],r[role])
  assert role==t and all(r[k]==v for k,v in desc.items())
 with md._archive((Path(assets)/r['container']).absolute()) as z:
  x=md._member(z,physical(n,r['image']),n,False)
  y=md._member(z,physical(n,r['mask']),n,True,(x.shape[1],x.shape[0]))
 return x,y
