from pathlib import Path
import requests,zipfile,io,struct
class File(io.RawIOBase):
 def __init__(self,url):
  self.url=url;self.pos=0;self.size=1;self.bytes=0;self.s=requests.Session()
  self.get(0,128)
 def seek(self,offset,whence=0):
  self.pos=[0,self.pos,self.size][whence]+offset
  if self.pos<0:raise ValueError()
  return self.pos
 def tell(self):return self.pos
 def seekable(self):return True
 def get(self,i,n):
  assert 0<n<12*2**20 and self.bytes+n < 830*2**20
  with self.s.get(self.url,headers={'Range':f'bytes={i}-{i+n-1}'},stream=True,timeout=55)as r:
   assert r.status_code==206,r.status_code
   cr=r.headers['Content-Range']
   assert cr.startswith(f'bytes {i}-{i+n-1}/'),cr
   self.size=int(cr.split('/')[-1]);self.bytes+=n
   b=r.content
   assert len(b)==n
   return b
 def read(self,n=-1):
  n=min(self.size-self.pos,n if n>=0 else self.size)
  if n<=0:return b''
  b=self.get(self.pos,n);self.pos+=n;return b
class Block(io.RawIOBase):
 def __init__(self,file,offset,size):self.file=file;self.offset=offset;self.size=size;self.pos=0
 tell=File.tell
 seek=File.seek
 seekable=File.seekable
 def read(self,n=-1):
  n=min(self.size-self.pos,n if n>=0 else self.size)
  if n<=0:return b''
  b=self.file.get(self.pos+self.offset,n);self.pos+=n;return b
f=File('https://huggingface.co/datasets/GlowBond/EuRoC_MAV_Dataset/resolve/main/machine_hall.zip')

import tempfile,zlib,time
with zipfile.ZipFile(f)as z:
 k=next(k for k in z.infolist() if k.filename.endswith('MH_05_difficult.zip'))
 assert k.compress_type==8 and k.file_size<835*2**20
 start=k.header_offset+30+sum(struct.unpack('<HH',f.get(k.header_offset+26,4)))
 with tempfile.TemporaryFile(dir='.') as tmp:
  dec=zlib.decompressobj(-15);crc=0
  for i in range(0,k.compress_size,10*2**20):
   if i%(100*2**20)==0:print(i,k.compress_size,flush=True)
   for trial in range(4):
    try:
     b=f.get(start+i,min(10*2**20,k.compress_size-i));break
    except requests.RequestException:
     if trial==3:raise
     time.sleep(2**trial)
   plain=dec.decompress(b,16*2**20);assert not dec.unconsumed_tail
   tmp.write(plain);crc=zlib.crc32(plain,crc)
  assert dec.eof and crc==k.CRC and tmp.tell()==k.file_size
  with zipfile.ZipFile(tmp)as v:
   for c in v.infolist():
    for item in ('imu0','state_groundtruth_estimate0'):
     if c.filename.endswith(item+'/data.csv'):
      out=Path('mh05-'+item+'.csv')
      assert c.file_size<26*2**20
      out.write_bytes(v.read(c))
      print(out,f.bytes,flush=True)
