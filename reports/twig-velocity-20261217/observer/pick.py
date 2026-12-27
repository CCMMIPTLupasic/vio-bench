"""Export one complete local update from an existing Tree Tunnel graph replay."""
import os,numpy as np
from pathlib import Path
from tools.native_joint.joint_packet import JointStepper
from tools.native_joint.velocity_window import _prior
from tools.native_joint.run_online import stream_tuning
from tools.native_joint.streaming import PoseStream,StreamTuning
from tools.native_joint.motion_bias import fit_bias
from score import load
a=load('m3ed','main')
tuning=StreamTuning(**stream_tuning('balanced-observer'))
stream=PoseStream(a['T'],a['K'],a['stamps'],a['rates'],a['acc'],tuning=tuning)
updates={}
for end,n in a['edges'][tuning.bias_warmup-1::10]:
    if n>=10:
        block=a['pairs'][:n]
        updates[a['native'][end,0]]=fit_bias(block[:,0],block[:,1:])
stream.course._observe=lambda native,image: updates.get(native[0])
step=JointStepper.step
def capture(self,packet,gyro,rows):
    state={name:np.copy(getattr(self,name)) for name in ['scores','start','offset','distance','position','stamp']}
    out,stats=step(self,packet,gyro,rows)
    t=packet[-1,0]-a['native'][0,0]
    if t>30 and self.covariance is not None and abs(stats[1]-1)>.01 and stats[2]>=15:
        print(t,len(rows),stats,np.sqrt(_prior(self.covariance,stats[1])[3,3]),np.linalg.norm(np.diff(packet[:,1:4],axis=0),axis=1),np.linalg.norm(np.diff(np.vstack([state['position'],out[:,1:4]]),axis=0),axis=1))
        np.savez_compressed('tree_packet.npz',K=a['K'],T=a['T'],rows=rows,packet=packet,gyro=gyro.as_quat(),out=out,stats=stats,cov=self.covariance,elapsed=t,**state)
        raise StopIteration
    return out,stats
JointStepper.step=capture
for k,p in enumerate(a['native']):
    try:stream.push(p,a['projected'][k],None,lambda:a['obs'][k-2].astype(float))
    except StopIteration:break
else:raise RuntimeError('No matching triplet')
