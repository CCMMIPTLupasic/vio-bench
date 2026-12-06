"""CPU root-cause probes on frozen CT3 packets and a derived image proxy."""
import csv,hashlib,json,os,time
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/m3ed-root-cause-20261206'
PACKET=ROOT/'results/m3ed-sparse-stereo-20261205/runtime'
VIDEO=ROOT/'results/baseline-suite-20261127/m3ed-error-components/inputs'
COUNTS=(171,201,301,501,751,901,971,1025)
TRACKS=('ct3','lk_proxy','ct3_refined')
OPTS=dict(winSize=(17,17),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.005))


def flow(src,dst,p,initial=None):
    out=np.full_like(p,np.nan);good=np.zeros(len(p),bool)
    active=np.flatnonzero(np.isfinite(p).all(1))
    if not len(active):return out,good
    pp=p[active,None].astype(np.float32)
    init=None if initial is None else initial[active,None].astype(np.float32).copy()
    q,ok,_=cv2.calcOpticalFlowPyrLK(src,dst,pp,init,flags=0 if init is None else cv2.OPTFLOW_USE_INITIAL_FLOW,**OPTS)
    if q is None:return out,good
    rev,back,_=cv2.calcOpticalFlowPyrLK(dst,src,q,None,**OPTS)
    if rev is None:return out,good
    h,w=dst.shape;x,y=q[:,0].T
    valid=ok.ravel().astype(bool)&back.ravel().astype(bool)&np.isfinite(q[:,0]).all(1)&(np.linalg.norm((rev-pp)[:,0],axis=1)<.35)&(x>12)&(x<w-13)&(y>12)&(y<h-13)
    out[active[valid]]=q[valid,0];good[active[valid]]=True
    return out,good


def candidates(images,q,ct3,visible,query_valid):
    chain=np.full_like(ct3,np.nan);refined=np.full_like(ct3,np.nan)
    lv=np.zeros(visible.shape,bool);rv=lv.copy()
    born=q[:,0].astype(int)
    for s in np.unique(born):
        ids=np.flatnonzero((born==s)&query_valid);p=q[ids,1:]
        chain[s,ids]=p;refined[s,ids]=p;lv[s,ids]=True;rv[s,ids]=True
        for j in range(s+1,len(images)):
            chain[j,ids],lv[j,ids]=flow(images[j-1],images[j],chain[j-1,ids])
            eligible=ids[visible[j,ids]&np.isfinite(ct3[j,ids]).all(1)]
            refined[j,eligible],rv[j,eligible]=flow(images[s],images[j],q[eligible,1:],ct3[j,eligible])
    return dict(ct3=ct3,lk_proxy=chain,ct3_refined=refined),dict(ct3=visible,lk_proxy=lv,ct3_refined=rv)


def stats(a):
    a=np.asarray(a,dtype=float);a=a[np.isfinite(a)]
    return dict(n=len(a),median=float(np.median(a)) if len(a) else None,p10=float(np.quantile(a,.1)) if len(a) else None,
                p90=float(np.quantile(a,.9)) if len(a) else None,mean=float(np.mean(a)) if len(a) else None)


def skew(t):return np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])


def triangulate(xy,frames,K,R,C):
    cw=R[frames].transpose(0,2,1);P=np.concatenate([cw,-np.einsum('nij,nj->ni',cw,C[frames])[...,None]],axis=2)
    rays=np.c_[(xy[:,0]-K[0,2])/K[0,0],(xy[:,1]-K[1,2])/K[1,1],np.ones(len(xy))]
    a=np.stack([rays[:,0,None]*P[:,2]-P[:,0],rays[:,1,None]*P[:,2]-P[:,1]],axis=1).reshape(-1,4)
    _,_,v=np.linalg.svd(a,full_matrices=False)
    return None if abs(v[-1,3])<1e-12 else v[-1,:3]/v[-1,3]


def projection(world,R,C,K):
    c=R.T@(world-C)
    if c[2]<=.3:return None
    return c[:2]/c[2]*np.diag(K)[:2]+K[:2,2]


def geometry(q,xy,visible,query_valid,K,R,C):
    epipolar=[];heldout=[];cheirality_failed=0;eligible=0
    inv=np.linalg.inv(K)
    for i in np.flatnonzero(query_valid):
        s=int(q[i,0]);selected=np.flatnonzero(visible[:,i]&(np.arange(len(xy))>=s)&np.isfinite(xy[:,i]).all(1))
        for j in selected:
            t=R[j].T@(C[s]-C[j])
            if j==s or np.linalg.norm(t)<.1:continue
            F=inv.T@skew(t)@(R[j].T@R[s])@inv;line=F@np.r_[q[i,1:],1.]
            denom=np.linalg.norm(line[:2])
            if denom>1e-12:epipolar.append(abs(np.dot(line,np.r_[xy[j,i],1.]))/denom)
        if len(selected)<4:continue
        train=selected[:-1];target=selected[-1]
        if np.linalg.norm(np.ptp(C[train],axis=0))<=.1:continue
        eligible+=1;world=triangulate(xy[train,i],train,K,R,C)
        uv=None if world is None else projection(world,R[target],C[target],K)
        if uv is None:cheirality_failed+=1
        else:heldout.append(float(np.linalg.norm(uv-xy[target,i])))
    return dict(epipolar_px=stats(epipolar),epipolar_over2px=int(np.sum(np.array(epipolar)>2)),epipolar_over4px=int(np.sum(np.array(epipolar)>4)),
                heldout_px=stats(heldout),heldout_eligible=eligible,heldout_cheirality_failed=cheirality_failed,
                caveat='GT epipolar/heldout consistency is depth-free, but coherent along-epipolar flow bias can pass')


def ncc(src,dst,p,q):
    if not np.isfinite(np.r_[p,q]).all():return np.nan
    if min(*p,*q)<5 or p[0]>src.shape[1]-6 or q[0]>dst.shape[1]-6 or p[1]>src.shape[0]-6 or q[1]>dst.shape[0]-6:return np.nan
    a=cv2.getRectSubPix(src,(9,9),tuple(map(float,p))).astype(float).ravel();b=cv2.getRectSubPix(dst,(9,9),tuple(map(float,q))).astype(float).ravel()
    a-=a.mean();b-=b.mean();den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den>1e-8 else np.nan


def solve(q,target,rho,R,K):
    rays=np.c_[(q[:,0]-K[0,2])/K[0,0],(q[:,1]-K[1,2])/K[1,1],np.ones(len(q))]
    X=(rays/rho[:,None])@R.T;uv=(target-K[:2,2])/np.diag(K)[:2]
    A=np.zeros((len(q),2,3));A[:,0,0]=1;A[:,1,1]=1;A[:,:,2]=-uv
    b=uv*X[:,2,None]-X[:,:2];initial=np.linalg.lstsq(A.reshape(-1,3),b.ravel(),rcond=None)[0]
    def residual(t):
        Y=X+t;z=Y[:,2];z=np.where(np.abs(z)<.01,np.where(z<0,-.01,.01),z)
        pred=Y[:,:2]/z[:,None]*np.diag(K)[:2]+K[:2,2]
        return (pred-target).ravel()
    fit=least_squares(residual,initial,loss='huber',f_scale=2,max_nfev=60)
    return fit.x,dict(success=bool(fit.success),nfev=fit.nfev,median_reprojection_px=float(np.median(np.linalg.norm(residual(fit.x).reshape(-1,2),axis=1))),behind_fraction=float(np.mean((X+fit.x)[:,2]<=0)))


def run():
    setup=json.loads((OUT/'setup.json').read_text());start=time.perf_counter();cv2.setNumThreads(4)
    packet=np.load(PACKET/'method-input.npz');gt=np.load(PACKET/'evaluation-only.npz');K=packet['K'];fb=float(packet['fb'])
    mapping=list(csv.DictReader((VIDEO/'video-frame-map.csv').open()))
    for p,expected in setup['input_SHA256'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==expected
    # Cheap exact synthetic case validates transform/translation direction.
    rng=np.random.default_rng(42);q=rng.uniform([100,80],[500,320],(50,2));rho=np.ones(50)/10;t=np.array([.1,-.04,-.7]);rays=np.c_[(q-K[:2,2])/np.diag(K)[:2],np.ones(50)]*10
    y=rays+t;target=y[:,:2]/y[:,2,None]*np.diag(K)[:2]+K[:2,2];estimated,_=solve(q,target,rho,np.eye(3),K);np.testing.assert_allclose(estimated,t,rtol=0,atol=1e-7)
    needed=set(f for count in COUNTS for f in range(count-12,count));images={};video=cv2.VideoCapture(str(VIDEO/'ride.mp4'));assert video.isOpened()
    for f in range(max(needed)+1):
        ok,img=video.read();assert ok
        if f in needed:images[f]=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    video.release();geometries=[];image_rows=[];pairs=[];candidate_arrays={}
    for count in COUNTS:
        key=f'w{count}_';q=packet[key+'query'];ct3=packet[key+'tracks'];visible=packet[key+'visible'];valid=packet[key+'valid_query'];born=q[:,0].astype(int)
        rc=gt[key+'Rwc'];pc=gt[key+'position'];gyro=packet[key+'rotations'];tt=packet[key+'timestamps'];first=count-12
        for j,timestamp in enumerate(tt):assert abs(float(mapping[first+j]['camera_timestamp_s'])-timestamp)<1e-8
        view=[images[first+j] for j in range(12)];tracks,masks=candidates(view,q,ct3,visible,valid)
        for name in TRACKS:
            candidate_arrays[key+name]=tracks[name];candidate_arrays[key+name+'_valid']=masks[name]
            geometries.append(dict(window=count,tracker=name,**geometry(q,tracks[name],masks[name],valid,K,rc,pc)))
        birth_error=np.linalg.norm(ct3[born,np.arange(len(q))]-q[:,1:],axis=1)
        for s in range(6):
            for gap in (1,3,6):
                j=s+gap
                if j>=12:continue
                ids=np.flatnonzero((born==s)&valid&visible[j]);common=ids.copy()
                for name in TRACKS:common=common[masks[name][j,common]&np.isfinite(tracks[name][j,common]).all(1)]
                for name in TRACKS:
                    available=ids[masks[name][j,ids]&np.isfinite(tracks[name][j,ids]).all(1)]
                    photo=[ncc(view[s],view[j],q[i,1:],tracks[name][j,i]) for i in common]
                    shift=np.linalg.norm(tracks[name][j,common]-ct3[j,common],axis=1)
                    image_rows.append(dict(window=count,birth=s,target=j,tracker=name,CT3_eligible=len(ids),available=len(available),common=len(common),NCC=stats(photo),shift_from_CT3_px=stats(shift)))
                rho=packet[key+'source_rho'];prec=packet[key+'source_precision']
                common=common[(prec[common]>0)&(rho[common]>1.5/fb)]
                if len(common)<10:continue
                truth=rc[j].T@(pc[s]-pc[j]);distance=float(np.linalg.norm(truth))
                for name in TRACKS:
                    for depth in ('corrected','raw'):
                        rr=rho[common]-(1.5/fb if depth=='raw' else 0)
                        for rotation,Rs in [('GT',rc),('gyro',gyro)]:
                            estimate,fit=solve(q[common,1:],tracks[name][j,common],rr,Rs[j].T@Rs[s],K)
                            variant=f'{name}_{depth}_{rotation}'
                            pairs.append(dict(window=count,birth=s,target=j,gap_s=float(tt[j]-tt[s]),variant=variant,points=len(common),GT_distance_m=distance,
                                along_GT_ratio=float(estimate@truth/distance**2) if distance>=.1 else None,
                                length_ratio=float(np.linalg.norm(estimate)/distance) if distance>=.1 else None,
                                direction_deg=float(np.degrees(np.arccos(np.clip(estimate@truth/(np.linalg.norm(estimate)*distance),-1,1)))) if distance>=.1 and np.linalg.norm(estimate)>1e-8 else None,
                                translation_error_m=float(np.linalg.norm(estimate-truth)),estimate=estimate.tolist(),truth=truth.tolist(),**fit))
        print('window',count,'geometry',geometries[-3]['epipolar_px'],'CT3birthpx',stats(birth_error[valid]),flush=True)
    np.savez_compressed(OUT/'candidate-tracks.npz',**candidate_arrays)
    for name,value in [('geometry',geometries),('image-comparison',image_rows),('translation-pairs',pairs)]:
        (OUT/f'{name}.json').write_text(json.dumps(value,indent=2))
    summary=[]
    for variant in setup['variants'][2:]:
        rows=[r for r in pairs if r['variant']==variant];moving=[r for r in rows if r['along_GT_ratio'] is not None]
        summary.append(dict(variant=variant,pairs=len(rows),moving_pairs=len(moving),along_GT_ratio=stats([r['along_GT_ratio'] for r in moving]),
            length_ratio=stats([r['length_ratio'] for r in moving]),direction_deg=stats([r['direction_deg'] for r in moving]),
            failures=sum(not r['success'] for r in rows),behind_pairs=sum(r['behind_fraction']>0 for r in rows)))
    result=dict(status='done',translation=summary,CPU_wall_s=time.perf_counter()-start,source_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                scope='Offline GT-assisted diagnostic only; not VO/trajAPE. LK uses lossy MP4 graph8.33Hz,not native25Hz. Samepoints across12motion arms. GT+CT3depth reference not independent truth.')
    (OUT/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':run()
