"""KLT controls for low coverage, operating on identical rectified depths."""
from fresh import *
from functools import lru_cache
import textwrap
dst=Path('feature');dst.mkdir(exist_ok=True)
modes=('low','clahe','grid','rescue','seed','gridseed')
def prepared():
    code=inspect.getsource(packet_scale.track_rows)
    code=code.replace('inverse_depth, i, j):','inverse_depth, i, j, guess):')
    code=code.replace('source, target, u, u.copy(),','source, target, u, np.ascontiguousarray(guess, dtype=np.float32).reshape(-1,1,2),')
    env=dict(np=np);exec(textwrap.dedent(code),env);return env['track_rows']
predict=prepared()
def features(image,rho,weight,mode):
    if mode=='grid':
        h,w=image.shape
        corners=[]
        for i in range(0,h,h//4):
            for j in range(0,w,w//4):
                xy=cv2.goodFeaturesToTrack(image[i:i+h//4,j:j+w//4],44,.005,9,blockSize=5)
                if xy is not None:corners.extend(xy[:,0]+[j,i])
        u=np.array(corners,dtype=float).reshape(-1,2)
    else:
        xy=cv2.goodFeaturesToTrack(image,700,.0005 if mode=='low' else .005,10,blockSize=5)
        u=xy[:,0].astype(float) if xy is not None else np.empty((0,2))
    h,w=image.shape;u=u[(u>14).all(1)&(u<[w-14,h-14]).all(1)]
    dep,_,valid=sample_maps(rho,weight,u)
    return image,u[valid],dep[valid]
def entry(D,n):
    engine=stereo_input.matcher(settings)
    enhancer=cv2.createCLAHE(clipLimit=3.,tileGridSize=(8,8))
    fb=D['fb']
    @lru_cache(maxsize=3)
    def frame(i):
        image=pixel(n,i);right=cv2.imread(str(Path('frames')/n/f'{i:05d}-1.png'),0)
        z=stereo_input.metric_depth(engine.compute(image,right),fb)
        rho,w=inverse_depth_prior(z,z_min=.3,z_max=fb/2,sigma_abs_m=.03,sigma_rel=.02,max_precision=1e6,noise_model='disparity',sigma_disp_px=.5,stereo_fb=fb)
        m=w>0;rho[m]=rho[m].astype(float)+1.5/fb
        invalid=(rho<=2/fb)|(rho>=1/.3)
        rho[invalid]=0.;w[invalid]=0.
        enhanced=enhancer.apply(image)
        return {key:features(enhanced if key=='clahe' else image,rho,w,key) for key in ('base','low','clahe','grid')}
    return frame
def seeded(source,target,i,j,R,S,K):
    a,u,d=source
    f=np.diag(K)[:2];c=K[:2,2]
    h=((u-c)/f)@R[:,:2].T+R[:,2]+d[:,None]*S
    guess=h[:,:2]/np.maximum(.25,h[:,2:])*f+c
    good=np.isfinite(guess).all(1)&(h[:,2]>.25)&(guess>4).all(1)&(guess<[a.shape[1]-4,a.shape[0]-4]).all(1)
    guess[~good]=u[~good]
    return predict(a,target[0],u,d,i,j,guess)
def revised(D,n,obs):
    clock=D['t'];T=D['T'];C=T[:3,:3]
    R=integrate(clock,D['stamps'],D['rates'])
    frame=entry(D,n)
    velocities={k:np.zeros(3) for k in ('seed','gridseed')}
    out={k:[] for k in modes}
    for l,raw in enumerate(obs):
        images=[frame(2*l+k) for k in range(3)]
        rows={k:[] for k in modes}
        for a,b in [(0,1),(1,2)]:
            k=2*l+a
            rel=(R[k].inv()*R[k+1]).as_matrix()
            A=C.T@rel@C;dt=clock[k+1]-clock[k]
            for tag in ('low','clahe','grid'):
                for i,j in [(a,b),(b,a)]:
                    src,u,d=images[i][tag]
                    rows[tag].append(packet_scale.track_rows(src,images[j][tag][0],u,d,i,j))
            for tag in velocities:
                typ='base' if tag=='seed' else 'grid'
                q=C.T@(velocities[tag]*dt+rel@T[:3,3]-T[:3,3])
                left=images[a][typ];right=images[b][typ]
                f=seeded(left,right,a,b,A.T,-A.T@q,D['K'])
                h=seeded(right,left,b,a,A,q,D['K'])
                rows[tag].extend((f,h))
                fit=solve(np.vstack([f,h]),D['K'],A,a,b)
                if fit is not None:velocities[tag]=(C@fit+T[:3,3]-rel@T[:3,3])/dt
                else:velocities[tag]*=.8
            for i,j in [(a,b),(b,a)]:
                old=raw[(raw[:,0]==i)&(raw[:,1]==j)]
                alt=rows['grid'][-2 if i==a else -1]
                rows['rescue'].append(alt if len(old)<32 and len(alt)>len(old) else old)
        for key in modes:out[key].append(np.vstack(rows[key]).astype(np.float32).astype(float))
    return out
def rates(n,kind,D,obs):
    init,ok=initialize(D,obs)
    state=[stream(D),stream(D)];state[1].enable_stereo_guard(D['fb'],limit=.20)
    out=[[],[]]
    for i,x in enumerate(init):
        image=pixel(n,i)
        for s,q in zip(state,out):q.extend(s.push(x,x,image,lambda:obs[(i-2)//2]))
    paths=np.array(out)
    np.savez_compressed(dst/f'{n}-{kind}.npz',init=init,valid=ok,base=paths[0],guard=paths[1])
    a=dict(gt=reference(n),lever=np.zeros(3),live=init)
    rows=[]
    for tag,p in zip(('base','guard'),paths):
        r=e.score(a,p)
        rows.append(dict(route=n,kind=kind,tag=tag,missed=int((~ok).sum()),coverage_pct=100*ok.mean(),med_tracks=np.median([len(x)/4 for x in obs]),**r))
    print(time.strftime('%H:%M:%S'),n,kind,int((~ok).sum()),round(rows[0]['med_tracks'],1),[round(float(r['ape']),3) for r in rows],flush=True)
    return rows
def trial_features(n):
    if (dst/f'{n}.csv').exists():return
    D,obs=setup(n)
    f=dst/f'{n}-data.npz'
    if not f.exists():
        values=revised(D,n,obs)
        data={}
        for key,x in values.items():
            data[key]=np.vstack(x).astype(np.float32)
            data[key+'_ends']=np.cumsum(list(map(len,x)))
        np.savez_compressed(f,**data)
    else:
        data=np.load(f);values={key:np.split(data[key].astype(float),data[key+'_ends'][:-1]) for key in modes}
    rows=rates(n,'initial',D,obs)
    for k in ('base','guard'):e.validate(np.load(dst/f'{n}-initial.npz')[k],np.load(more/f'{n}.npz')[k])
    for key in modes:rows.extend(rates(n,key,D,values[key]))
    save(str(dst/f'{n}.csv'),rows)
if __name__=='__main__':
    stable_bias()
    for n in sys.argv[1:] or ('penno_night','hall_night','sand','ponds','hall_day','city','long','penno','ritten'):
        if (dst/'stop').exists():raise SystemExit()
        trial_features(n)
