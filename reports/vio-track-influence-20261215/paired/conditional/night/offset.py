"""Generate a lagged stereo offset trace from previously logged observations, without loading reference poses."""
from triangulate import inverse,fit_intercept
from labels import d,groups,write,fresh
from rays import rotations,ray_error
import numpy as np
from pathlib import Path
import json,zipfile
OFFSET={'n44':'sandRolling','n45':'pondsRolling','n46':'m3edRolling'}
def schedule(name):
    if name=='m3ed':
        a,_,clock=fresh()
        imu=np.load(d/'m3ed-imu.npz')
    else:
        z=np.load(d/(name+'-fresh.npz'))
        a,clock=z['rows'].astype(float),z['clock']
        imu=np.load(d/(name+'.npz'))
    disp=np.load(d/(name+'-disparity.npy'))
    K,T=imu['K'],imu['T']
    G,gaps=rotations(clock,K,T,imu['stamps'],imu['rates'])
    history=[]
    for ids in groups(a):
        s,k=a[ids[0],:2].astype(int)
        if len(ids)<12 or gaps[k]!=gaps[s]:continue
        X=a[ids,3:5];Y=a[ids,5:7];q=a[ids,7];raw=disp[ids]
        eligible=(q>=.85)&(raw>=2)&(raw<64)
        R=G[k].T@G[s]
        axis=ray_error(X,Y,q,K,R)[2]
        inv,err,parallax=inverse(X,Y,K,R,axis)
        ok=eligible&(err<2)&(parallax>6)
        if ok.sum()>=12 and np.percentile(raw[ok],80)-np.percentile(raw[ok],20)>3:
            delta=fit_intercept(inv[ok]*np.sign(np.median(inv[ok])),raw[ok])
            if np.isfinite(delta):history.append([clock[k],delta])
    assert len(history)>30
    t,y=np.array(history).T
    values=[]
    for k,stamp in enumerate(clock):
        hold=(t<=stamp-1)&(t>stamp-31)
        value=np.clip(np.median(y[hold]),0.,3.) if hold.sum()>=30 else 1.5
        values.append(dict(ds=name,k=k,stamp_ns=round(stamp*1.e9),n=int(hold.sum()),px=float(value)))
    return values

def build(batch,name,rows):
    source={'m3ed':'n35','sand':'n32','ponds':'n33'}[name]
    with zipfile.ZipFile(d/(source+'.zip')) as z:files={k:z.read(k) for k in z.namelist()}
    s=files['hook.py'].decode()
    data={str(r['stamp_ns']):r['px'] for r in rows}
    assert len(data)==len(rows)
    files['schedule.json']=json.dumps(data,sort_keys=True).encode()
    s=s.replace("    load=StereoReader.load","    import json\n    trace=json.loads((Path(__file__).parent/'schedule.json').read_text())\n    load=StereoReader.load")
    s=s.replace("+1.5/self.fb","+trace[str(int(stamp))]/self.fb").replace('APPLY_M3ED_OFFSET_1.5','APPLY_ROLLING_TRACE')
    assert 'trace[str(int(stamp))]' in s and 'from pathlib import Path' in s
    x=files['runner.py'].decode().replace('APPLY_M3ED_OFFSET_1.5','APPLY_ROLLING_TRACE')
    x=x.replace('    identity=dict(job=',"    spec=dict(spec,offset_sha256=hashlib.sha256((dst/'schedule.json').read_bytes()).hexdigest())\n    identity=dict(job=")
    assert 'offset_sha256' in x
    for key,text in [('hook.py',s),('runner.py',x)]:
        compile(text,key,'exec')
        files[key]=text.encode()
    files['jobs.json']=json.dumps([[name,m] for m in ['balanced','dualGuard']]).encode()
    with zipfile.ZipFile(d/(batch+'.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for k,v in files.items():z.writestr(k,v)
    (d/('launch_'+batch+'.py')).write_text((d/'launch_n2.py').read_text().replace("r/'n2'","r/'"+batch+"'"))

if __name__=='__main__':
    import sys
    total=[]
    for batch,name in OFFSET.items():
        name=name.replace('Rolling','')
        rows=schedule(name)
        if '--build' in sys.argv:build(batch,name,rows)
        with zipfile.ZipFile(d/(batch+'.zip')) as z:
            table=json.loads(z.read('schedule.json'))
            np.testing.assert_allclose([r['px'] for r in rows],[table[str(r['stamp_ns'])] for r in rows],atol=1.e-6)
        print(batch,name,len(rows),np.quantile([r['px'] for r in rows],[0,.25,.5,.75,1]))
        total+=rows
    write('offsets.csv',total)
