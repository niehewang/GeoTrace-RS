"""Hold out all administrative areas outside a fixed set. No pixel data used to sample."""
import hashlib,collections
TRAIN=('Selangor','Perak','Kedah')
VAL=('Johor','W.P Kuala Lumpur')
TEST=('Terengganu','Pahang','Penang','Perlis','Sarawak','Kelantan','Sabah')
def state(r):return r['group'].split('/')[1]
def role(r):
 s=state(r)
 if s in TRAIN:return 'train'
 if s in VAL:return 'val'
 if s in TEST:return 'test'
 if s=='Water':return 'unassigned'
 raise ValueError(s)
def sortkey(r):return hashlib.sha256(('GeoTrace-RS-region|'+r['uid']).encode()).hexdigest()
def check(records):
 assert len(records)==4007 and len({r['uid'] for r in records})==4007
 assert set(state(r) for r in records)==set(TRAIN+VAL+TEST+('Water',))
 print(collections.Counter(role(r) for r in records),flush=True)
 assert all(r['shape']==[1024,1024] for r in records)
 assert len(set(r['pixel_sha256'] for r in records))==4007
 assert len(set(r['group'] for r in records))==51
 assert collections.Counter(role(r) for r in records)==dict(train=2344,val=508,test=860,unassigned=295)
def confirmation(records):
 check(records)
 train=[r for r in records if role(r)=='train']
 val=[]
 for s,d in [('Johor','Rural'),('Johor','Urban'),('W.P Kuala Lumpur','Urban')]:
  pool=[r for r in records if state(r)==s and r['domain']==d]
  val+=sorted(pool,key=sortkey)[:32]
 assert len(val)==96 and all(role(r)=='val' for r in val)
 return train,val
