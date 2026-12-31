import hashlib, time
def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for buf in iter(lambda:f.read(1<<20),b''):h.update(buf)
 return h.hexdigest()

def log(*a):print(time.strftime('%F %T'),*a,flush=True)
