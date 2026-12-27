"""Log the inputs to the last stage on one dedicated run. APE computed afterwards."""
import numpy as np
from pathlib import Path
import os
def attach(consumer):
    stream=consumer.stream
    pre=[];post=[];gyro=[];info=[];gains=[];tilt=[];head=[];anchors=[];native=[]
    pub=stream._window_row
    def read(row,g,valid,gain=1.,*,flush=False):
        if not flush:
            pre.append(row.copy())
            gyro.append([*g,float(valid)])
            if len(pre)%2==0:
                c=stream.joint.covariance
                info.append(np.full((10,10),np.nan) if c is None else c.copy())
                gains.append([0.,gain,0.])
        z=pub(row,g,valid,gain,flush=flush)
        if not flush:tilt.append(stream.window.impulse.copy())
        return z
    stream._window_row=read
    observe=stream.gyro_tilt.advance
    def transform(*args,**kw):
        y=observe(*args,**kw)
        post.append(y.copy())
        return y
    stream.gyro_tilt.advance=transform
    render=consumer.anchor.apply
    def apply(rows):
        for row in rows:
            head.append(row.copy());anchors.append(consumer.anchor.time)
        return render(rows)
    consumer.anchor.apply=apply
    forward=stream.push
    def push(row,*args,**kw):
        native.append(row.copy())
        return forward(row,*args,**kw)
    stream.push=push
    close=consumer.close
    def save(last):
        result=close(last)
        assert len(pre)==2*len(info)+1
        np.savez_compressed(Path(os.environ['ONLINE_TMP'])/'window-input.npz',
            T=stream.T,K=stream.K,stamps=stream.tilt.stamps,acc=stream.tilt.force,
            pre=pre,post=post[:len(pre)],gyro=gyro,cov=info,log=gains,tilt=tilt,
            head=head,at=anchors,native=native[:len(pre)])
        return result
    consumer.close=save
