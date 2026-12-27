from perturb import *
vals={}
for ds in CASES:
    cases,_,_=read_case(d.parents[3]/'vio-gpu-session-20261211',d.parent.parent/'revisions.zip',ds)
    for c in cases:
        for field in c:
            if field not in ('ds','k'):vals['%s_%d_%s'%(ds,c['k'],field)]=c[field]
np.savez_compressed(d/'samples.npz',**vals)
