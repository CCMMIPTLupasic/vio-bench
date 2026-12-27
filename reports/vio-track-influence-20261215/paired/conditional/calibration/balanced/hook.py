"""Install the two optional Balanced changes in the isolated GPU worker."""
import inspect
import os
from pathlib import Path
import textwrap

import numpy as np
from correction import HorizonScale

def configure(consumer,log):
    anchor=consumer.anchor
    tilt=consumer.stream.tilt
    assert anchor is not None
    scale=HorizonScale()
    update,apply=anchor.update,anchor.apply
    def advance(original,corrected):
        update(original,corrected)
        g=scale.update(original[0],original[1:4],corrected[1:4])
        log.write(f'{original[0]} {g} {len(scale.window)}\n')
    def extrapolate(rows):
        return scale.apply(apply(rows))
    anchor.update=advance
    anchor.apply=extrapolate
    fn=tilt.advance
    src=textwrap.dedent(inspect.getsource(fn))
    term='self.up_sum += _unit(up)'
    assert src.count(term)==1
    src=src.replace(term,'''self.up_sum += _unit(up)*np.exp(-(t-self.start_reference)/15.)''')
    env=dict(fn.__globals__)
    exec(compile(src,'<early vertical reference>','exec'),env)
    def one(pose):
        if tilt.previous is None:tilt.start_reference=float(pose[0])
        return env['advance'](tilt,pose)
    tilt.advance=one

def install(mode):
    from tools.native_joint import online_runtime
    assert mode=='singleHorizon'
    log=(Path(os.environ['ONLINE_TMP'])/'anchor.txt').open('w',buffering=1)
    start=online_runtime.Session.start
    def begin(session,stamps,loader,pool):
        configure(session.callback.consumer,log)
        print('INSTALLED',mode,flush=True)
        return start(session,stamps,loader,pool)
    online_runtime.Session.start=begin
