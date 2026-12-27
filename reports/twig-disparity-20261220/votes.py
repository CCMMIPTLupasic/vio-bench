from data import *
sys.path.insert(0,str(cal))
from metric_offset import solve_pair
from bias_tracks import relative_rotation
fb=63.45581447888104
def vote(rows,clock,stamps,rates,T,K,offset=1.5):
    out=[]
    for j in [0,1]:
        R=relative_rotation(clock[j],clock[j+1],stamps,rates,T)
        for i,k,r in [(j,j+1,R),(j+1,j,None if R is None else R.T)]:
            v=rows[(rows[:,0]==i)&(rows[:,1]==k)]
            d=v[:,6]*fb-offset
            value=None if r is None else solve_pair(v[:,2:4],v[:,4:6],d,K,r)
            out.append(-99. if value is None else value[0])
    return out
def actual():
    a=e.read('m3ed')
    rows=[]
    for k,raw in a['obs'].items():
        clock=a['head'][k:k+3,0]
        rows.append([clock[-1],*vote(raw.astype(float),clock,a['stamps'],a['rates'],a['T'],a['K'])])
    z=archived('m3ed')
    v=np.array(rows)
    np.testing.assert_allclose(v[:,0],z[:,3],atol=1.e-7,rtol=0.)
    print('Tree',len(v),np.sum((v[:,1:]>-90)!=(z[:,5:]>-90)),np.percentile(abs(v[:,1:]-z[:,5:]),[50,80,95,99,100]),flush=True)
    np.save('tree-rebuilt.npy',v)
def sparse(n):
    imu=np.load(cal/('gyro-'+n+'.npz'))
    with zipfile.ZipFile(cal/'observed.zip') as ar:
        z=np.load(io.BytesIO(ar.read('probe'+n+'/'+n+'.npz')))
        K=z['K'];rows=z['flow'].astype(float)
    hist=[]
    for q in np.split(rows,np.flatnonzero(np.diff(rows[:,0]))+1):
        t=q[0,0]*.12;R=relative_rotation(t,t+.12,imu['stamps'],imu['rates'],imu['T'])
        if R is None:continue
        y=solve_pair(q[:,1:3],q[:,3:5],q[:,5],K,R)
        hist.append([t+.12,-99. if y is None else y[0]])
    np.save(n+'-single.npy',np.array(hist))
    print(n,len(hist),flush=True)
if __name__=='__main__':
    actual()
    for n in ('m3ed','sand','ponds'):sparse(n)
