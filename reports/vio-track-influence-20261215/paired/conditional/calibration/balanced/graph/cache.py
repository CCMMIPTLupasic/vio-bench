from probe import inputs,DS,root
from baseline import open_case,HERE
import numpy as np
from pathlib import Path
out=root/'records'
out.mkdir(exist_ok=True)
for n in DS:
    a=inputs(n)
    b=open_case(next((HERE/'runs/wideA').glob('??'+n)))
    print(n,b['spec']['p'],b['spec']['anchor'],b['native'].shape,len(b['head']),flush=True)
    for k in ('T','K','gt','lever','acc','rates','stamps'):
        np.testing.assert_array_equal(a[k],b[k])
    relevant={k:a[k] for k in ('T','K','gt','lever','acc','rates','stamps')}
    keys=sorted(a['obs'])
    values=[a['obs'][k] for k in keys]
    for v in values:np.testing.assert_equal(v,v.astype(np.float32))
    relevant.update(keys=keys,cuts=np.cumsum([0]+[len(v) for v in values]),obs=np.concatenate(values).astype(np.float32))
    for label,q in [('main',a),('wide',b)]:
        relevant.update({label+'_'+k:q[k] for k in ('at','head','native','projected','edges','pairs')})
    np.savez_compressed(out/(n+'.npz'),**relevant)
