from setup_exp import *
from ablate import check
from collections import defaultdict
def gather(n):
    a=e.read(n);source=m if n=='m3ed' else s
    if n=='m3ed':
        target=interpolate(a,a['native'][:283,0])
        assert np.allclose(target[:,0],np.arange(34,317)*.12)
        plan=[(k,k+34+9,34) for k in range(0,282,2)]
    else:
        times=np.loadtxt(s/'metadata/data.csv',delimiter=',',usecols=0)/1e9
        np.testing.assert_allclose(times[:len(a['native'])],a['native'][:,0],atol=1e-6,rtol=0.)
        plan=[(k,f,0) for f in (599,819,859) for k in range(f-11,f-2,2)]
    samples=[];obs={};dense={};maskrows={}
    for k,f,shift in plan:
        uv,visible=packet(f,source)
        start=k+shift-(f-len(uv))
        assert start>=0 and start+2<len(uv)
        z=np.load(source/'track_cache'/('frame_%06d.npz'%f))
        query=z['queries'][0]
        if n=='m3ed':
            for tt in np.unique(query[:,0]).astype(int):
                chk=np.load(source/'query_points'/('frame_%06d.npz'%(f-len(uv)+tt)))
                sel=np.flatnonzero(query[:,0]==tt)
                np.testing.assert_allclose(chk['xy'],query[sel,1:],atol=1e-4)
                visible[:,sel]&=chk['valid'].astype(bool)
        rows=a['obs'][k].astype(float)
        matched=[];allct=[];part=[]
        for i,jj in [(0,1),(1,0),(1,2),(2,1)]:
            row=rows[(rows[:,0]==i)&(rows[:,1]==jj)]
            u,v=adjacent(uv,visible,start+i,start+jj)
            if not len(row) or not len(u):continue
            if n=='summer':
                path=s/'depth'/f'{k+i}.npz'
                if not path.exists():continue
                dep=np.load(path)['depth_m'];x,y=row[:,2:4].astype(int).T
                np.testing.assert_allclose(row[:,6]*dep[y,x],1,rtol=5.e-5)
                z=dep[tuple(np.rint(u).astype(int).T[::-1])]
                ok=np.isfinite(z)&(z>.15)&(z<80)
                allct.append(np.column_stack([np.full(ok.sum(),i),np.full(ok.sum(),jj),u[ok],v[ok],1/z[ok]]))
                part.append(row)
            d,ix=cKDTree(u).query(row[:,2:4]);sel=d<=4.
            # KLT anchors have minimum separation 10px. Keep a single pair per source.
            assert len(np.unique(ix[sel]))==sel.sum()
            q=row[sel];flow=(v-u)[ix[sel]]
            proxy=q.copy();proxy[:,4:6]=q[:,2:4]+flow
            matched.append(np.column_stack([q,flow,d[sel]]))
        z=np.vstack(matched);obs[k]=z
        if n=='summer':
            dense[k]=np.vstack(allct);maskrows[k]=np.vstack(part)
        else:
            q=z[:,:7].copy();proxy=q.copy();proxy[:,4:6]=q[:,2:4]+z[:,7:9]
            vals=[]
            for b in (q,proxy):
                _,scale,px,cross=j.measure(target[k:k+3],b,a['K'],a['T'])
                vals.extend([scale,px,cross])
            for row in np.column_stack([z,*vals]):
                samples.append(dict(zip('k i j x y tx ty rho dx dy dist klt_gain klt_px klt_cross ct_gain ct_px ct_cross'.split(),[k,*row])))
    if samples:save(out/'paired_points.csv',samples)
    return a,obs,dense,maskrows
def local(n):
    a,obs,dense,maskrows=gather(n)
    orig=j.JointStepper.step
    results=[]
    # Only the baseline advances the live state. Compare single updates from identical states.
    import copy
    def tap(self,packet,gyro,rows):
        k=np.searchsorted(a['native'][:,0],packet[0,0])
        if k in obs and rows is not None:
            z=obs[k];q=z[:,:7].copy();ct=q.copy();ct[:,4:6]=ct[:,2:4]+z[:,7:9]
            pts={'original':rows}
            for d in (.001,.5,1.5,3.,4.):
                sel=z[:,9]<=d
                pts['klt'+str(d)]=q[sel];pts['ct'+str(d)]=ct[sel]
            if n=='summer':
                pts.update(direct_ct=dense[k],direct_klt=maskrows[k])
            g=a['gt']
            truth=np.column_stack([np.interp(packet[:,0],g[:,0],p) for p in g[:,1:4].T])
            ref=np.linalg.norm(truth[2]-truth[0])
            for name,b in pts.items():
                tmp=copy.deepcopy(self)
                pos=self.position+R.from_quat(packet[0,4:]).apply(a['lever'])
                y,stats=orig(tmp,packet,gyro,b)
                end=y[-1,1:4]+R.from_quat(y[-1,4:]).apply(a['lever'])
                pred=np.linalg.norm(end-pos)
                results.append(dict(route=n,k=k,tag=name,total=len(b),kept=stats[2],solved=int(tmp.covariance is not None),ref=ref,pred=pred,absolute=abs(pred-ref),frac=100*(pred-ref)/max(ref,1e-10)))
        return orig(self,packet,gyro,rows)
    with patch.object(j.JointStepper,'step',tap):p,_,_=e.stream(a,'B0')
    e.validate(p,a['live'])
    return results
if __name__=='__main__':
    save(out/'local.csv',local('m3ed')+local('summer'))
