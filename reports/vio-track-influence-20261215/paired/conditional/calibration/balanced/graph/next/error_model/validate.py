import sys
import cv2
from real import run
from angular import *
from axis_stream import test
n=sys.argv[1]
cv2.setNumThreads(1)
target=list(csv.DictReader(open(n+'-result.csv')))
for mode in ('main','wide'):
    expected=next(r for r in target if r['method']=='checked' and r['mode']==mode)
    path=here/(n+'-'+mode+'-checked.npz')
    with np.load(path) as old:
        ref={k:old[k] for k in old.files}
    from run_stream import replay
    a=load(n,mode)
    from score import score
    p,y,h=replay(a,'balanced-turn-check')
    for key,actual in zip(['p','y','h'],[p,y,h]):
        np.testing.assert_allclose(actual,ref[key],atol=2.e-6,rtol=0.)
    r,_=score(n,a,p,y)
    assert abs(float(expected['ape'])-r['ape'])<2.e-6
    base=np.load(root/(n+'-'+mode+'-combined.npz'))['p']
    np.testing.assert_array_equal(p[:,0],base[:,0])
    if n!='rosario':np.testing.assert_allclose(p,base,atol=1.e-7,rtol=0.)
    print(n,mode,round(r['ape'],6),flush=True)
