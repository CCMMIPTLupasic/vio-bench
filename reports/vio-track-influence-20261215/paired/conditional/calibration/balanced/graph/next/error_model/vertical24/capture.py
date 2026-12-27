"""Instrument the unmodified post-graph estimator and record its final normal matrices."""
import numpy as np
import cv2, inspect,sys
from tools.native_joint import joint_packet as j
from tools.native_joint.streaming import PoseStream
from tools.native_joint.gyro_tilt import GyroTilt
from run_stream import replay
from score import load
from pathlib import Path
base=Path(__file__).resolve().parent
def observe(a,ref=None):
    pre=[];post=[];acc=[];gyro=[];info=[];data=[];logs=[]
    orig=j._solve;step=j.JointStepper.step;pub=PoseStream._publish;gt=GyroTilt.advance
    def record(prior,h,ht):
        v=np.einsum('ik,kj->ij',ht,h)
        C=np.linalg.inv(prior+v)
        # Keep the gain as a nuisance when measuring visual rotation information.
        W=v[:6,:6]-np.outer(v[:6,9],v[9,:6])/max(v[9,9],1.e-12)
        signal[0]=(C,W)
    src=inspect.getsource(orig)
    assert src.count('    return x')==1
    space=dict(vars(j),record=record)
    exec(src.replace('    return x','    record(prior,h,ht)\n    return x'),space)
    signal=[None]
    def collect(self,packet,g,rows):
        signal[0]=None
        out,diagnostics=step(self,packet,g,rows)
        good=signal[0] is not None and diagnostics[3]>0
        C,W=signal[0] if good else (np.full((10,10),np.nan),np.zeros((6,6)))
        for k in range(2):
            info.append(C.copy());data.append(W.copy());logs.append(diagnostics)
        return out,diagnostics
    def measure(self,row,g,ok,imp):
        q=gt(self,row,g,ok,imp)
        post.append(q.copy());return q
    def publish(self,row,g,ok):
        pre.append(row.copy());gyro.append(np.r_[g,float(ok)])
        out=pub(self,row,g,ok)
        acc.append(np.r_[self.tilt.impulse,self.tilt.delta,self.tilt.up_sum,self.gyro_tilt.delta])
        return out
    j._solve=space['_solve'];j.JointStepper.step=collect;PoseStream._publish=publish;GyroTilt.advance=measure
    try:p,y,h=replay(a,'balanced-turn-check')
    finally:j._solve=orig;j.JointStepper.step=step;PoseStream._publish=pub;GyroTilt.advance=gt
    for key,val in zip(('p','y','h'),(p,y,h)):
        if ref is not None:np.testing.assert_allclose(val,ref[key],atol=2.e-7,rtol=0.)
    assert len(pre)==len(post)==len(info)+1==len(y)
    np.testing.assert_array_equal(y[:,0],a['native'][:len(y),0])
    x={key:a[key] for key in ['native','at','head','stamps','acc','gt','lever','T','K']}
    return dict(**x,p=p,y=y,h=h,pre=np.array(pre),post=np.array(post),gyro=np.array(gyro),tilt=np.array(acc),
        cov=np.stack(info)[::2],visual=np.stack(data)[::2],log=np.stack(logs)[::2])
def capture(n,mode):
    tag=n+'-'+mode
    with np.load(base.parent/(tag+'-checked.npz')) as ref:
        a=observe(load(n,mode),ref)
    np.savez_compressed(base/(tag+'-input.npz'),**a)
    print(tag,len(a['y']),np.mean(np.isfinite(a['cov'][:,9,9])),flush=True)
if __name__=='__main__':
    cv2.setNumThreads(1)
    for mode in ('main','wide'):capture(sys.argv[1],mode)
