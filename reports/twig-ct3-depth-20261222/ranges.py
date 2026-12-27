"""Read-only, bounded HTTP byte ranges. Only selected OVC frames are retained."""
import functools,hashlib,h5py,requests,io,time,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
class Remote(io.RawIOBase):
 def __init__(self,url):
  self.url=url;self.bytes=0;self.offset=0;self.sessions=threading.local()
  self.etag=None
  self.read_at(0,128)
  self.cache=functools.lru_cache(maxsize=256)(self._block)
 def _block(self,i):
  return self.read_at(i*65536,min(65536,self.size-i*65536))
 def seekable(self):return True
 def readable(self):return True
 def tell(self):return self.offset
 def seek(self,offset,whence=0):
  self.offset=(0,self.offset,self.size)[whence]+offset
  return self.offset
 def read_at(self,offset,n):
  assert 0<n<16*1024**2
  for i in range(6):
   try:
    if not hasattr(self.sessions,'conn'):self.sessions.conn=requests.Session()
    with self.sessions.conn.get(self.url,headers={'Range':f'bytes={offset}-{offset+n-1}'},stream=True,timeout=32) as res:
     if res.status_code!=206:raise RuntimeError('Range request failed '+str(res.status_code))
     size=int(res.headers['Content-Range'].split('/')[-1]);etag=res.headers['ETag']
     if self.etag is None:self.etag=etag;self.size=size
     assert size==self.size and etag==self.etag and res.headers['Content-Range']==f'bytes {offset}-{offset+n-1}/{size}'
     b=res.content
     if len(b)!=n:raise RuntimeError('Partial response')
     self.bytes+=n
     return b
   except (requests.RequestException,RuntimeError) as e:
    if i==5:raise
    time.sleep(2**i)
 def readinto(self,b):
  i=self.offset;end=min(i+len(b),self.size)
  if i>=end:return 0
  if hasattr(self,"pending") and (i,end-i) in self.pending:
   x=self.pending.pop((i,end-i)).result()
  elif len(b)>100000:
   x=self.read_at(i,end-i)
  else:
   x=b''.join(self.cache(q) for q in range(i//65536,(end-1)//65536+1))[i%65536:][:end-i]
  b[:len(x)]=x;self.offset+=len(x)
  return len(x)
def source(ds):
 return 'https://m3ed-dist.s3.us-west-2.amazonaws.com/processed/'+ds+'/'+ds
if __name__=='__main__':
 r=Remote(source('car_forest_sand_1')+'_data.h5')
 with h5py.File(r,'r') as f:
  print(list(f['ovc']),list(f['ovc/imu']),list(f['ovc/left']))
  a=f['ovc/left/data']
  print(a.shape,a.chunks,a.compression,a.id.get_create_plist().get_filter(0) if a.compression else 'raw')
  print(f['ovc/ts'][:3],list(f['ovc/left/calib']))
  print(a.id.get_chunk_info_by_coord((0,0,0,0)),r.bytes)
