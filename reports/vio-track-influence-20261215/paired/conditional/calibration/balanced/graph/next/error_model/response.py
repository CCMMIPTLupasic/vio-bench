from angular import *
from tools.native_joint.turn_gain import TurnGain
def test(a,n,mode):
    j,t,g,v=map(np.asarray,zip(*segments(a)))
    def trial(tag,sg,sv,bias=0.):
        imu=g*np.array(sg)+[0.,bias,0.];graph=v*np.array(sv)
        state=TurnGain(np.eye(3))
        k=0
        for end,count in a['edges'][24::10]:
            while k<len(j) and j[k]<=end:
                state.history.append((imu[k,:2],graph[k,:2]-imu[k,:2]));k+=1
            state.update()
            yield a["native"][end,0]-a['native'][0,0],state.gain
    y=lambda d: [1.,1.+d,1.]
    cases=[('clean',y(0),y(0)),('bias',y(0),y(0),.005)]
    for d in (-.05,.05):
        tag='-' if d<0 else '+'
        cases.extend([('imuY'+tag,y(d),y(0)),('graphY'+tag,y(0),y(d)),('imuXY'+tag,[1.+d,1.+d,1.],y(0)),('sameY'+tag,y(d),y(d))])
    for args in cases:
        out=np.array(list(trial(*args)))
        true=np.load(root/(n+'-'+mode+'-combined.npz'))['h']
        if args[0]=='clean':np.testing.assert_allclose(out[:,1],true[:,-1],atol=1.e-7)
        active=out[:,1]!=0
        yield dict(ds=n,mode=mode,case=args[0],N=len(out),active=int(active.sum()),first=out[active,0][0] if active.any() else None,last=out[-1,1],error_if_no_prior_mismatch=args[1][1]*(1+out[-1,1])-1)
if __name__=='__main__':
    rows=[]
    for n in routes:
        for mode in ('main','wide'):
            res=list(test(load(n,mode),n,mode));rows.extend(res)
            print(n,mode,*[f"{100*r['last']:.1f}({r['active']})" for r in res])
    save('response.csv',rows)
