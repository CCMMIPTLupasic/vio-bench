"""Generate all derived reports from one audited set of trajectories."""
import sys
import audit,overview,curves,attitude,diagnosis,gravity_eval,replay
from audit import d,write
import numpy as np
name=sys.argv[1]
a=audit.read(d/name,True)
def saved(*args,**kwargs):return a
for module in (audit,overview,curves,diagnosis,gravity_eval,replay):
    module.read=saved
audit.run(name,True)
overview.main(name)
curves.study(name)
replay.run(name)
diagnosis.run(name)
ref=np.load(d/'ref.npz')
write('axis.csv',[dict(row,mode=m) for m in ['balanced','capture','gate85','shared','raysoft'] for row in attitude.axes(a[2]['m3ed',m,'p'],ref['gt'],ref['T'])])
gravity_eval.save(name)
