from pathlib import Path
import subprocess
cmd="""from pathlib import Path
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores,get_typestore
import cv2,numpy as np
ts=get_typestore(Stores.ROS1_NOETIC)
p=Path('/srv/mlteam/workspace/VIO-Benchmark/datasets/sequences')
for ds in ['Grass01','Grass02','Z-Rough-Road01']:
 with Reader(p/'raw_ros1'/(ds+'.bag')) as reader:
  cc=[c for c in reader.connections if c.topic.startswith('/camera/')]
  seen=set()
  for c,t,b in reader.messages(connections=cc):
   if c.topic in seen:continue
   seen.add(c.topic)
   m=ts.deserialize_ros1(b,c.msgtype)
   print(ds,c.topic,m.header.frame_id,m.header.stamp.sec,m.header.stamp.nanosec,getattr(m,'format',''))
   if 'depth' in c.topic:
    i=bytes(m.data).find(b'\\x89PNG')
    print(i,len(m.data),m.data[:12].tolist())
    if i>=0:
     z=cv2.imdecode(m.data[i:],cv2.IMREAD_UNCHANGED)
     print(z.shape,z.dtype,np.percentile(z,[0,30,50,80,95,100]))
   if len(seen)==len(cc):break
"""
subprocess.run([str(Path.home()/'mamba/envs/leap/bin/python'),'-c',cmd],check=True)
r=Path.home()/'vb'
d=r/'talk-live-v2'/'garden'/'fast'
print([p.name for p in d.iterdir()])
print((d/'online_depth.py').read_text()[:1000])
