"""Trajectory controls and paired uncertainty at multiple durations."""
from analyze import here, np, Rotation, CASES, write_csv, synchronized, json, zipfile, read_poses
from tools.track_influence.conditional import combine

def blocks(t,values):
    # Positive denotes smaller error of proposed variant. Fixed time blocks shared by both methods.
    idx=((t-t[0])/10).astype(int)
    q=np.unique(idx,return_inverse=True)[1]
    n=np.bincount(q)
    rng=np.random.default_rng(20261215)
    k=rng.integers(len(n),size=(5000,len(n)))
    totals=np.bincount(q,weights=values)
    reps=totals[k].sum(1)/n[k].sum(1)
    return dict(blocks=len(n),gain_mm=values.mean()*1000,low_mm=np.percentile(reps,2.5)*1000,
                high_mm=np.percentile(reps,97.5)*1000,blocks_better=int(sum(totals>0)),intervals=len(t))

def run(complete=False):
    audit=json.loads((here/'audit.json').read_text())
    rows={(r['ds'],r['variant']):r for r in audit['records']}
    jobs={(r['ds'],r['variant']):r for r in audit['jobs']}
    values=[]
    comparisons=[]
    checks={}
    with np.load(here/'poses.npz') as data:
        for ds in CASES:
            if ds+'_base' not in data:
                assert not complete
                continue
            with np.load(here.parents[2]/'vio-window-study-20261212'/(ds+'.npz')) as file:gt,lever=file['gt'],file['lever']
            K=['groups','full','base','local-unit-schur','local-pixel-schur','local-pooled-schur','bounded','shared','shared-a','shared-b','local-own']+['local-'+key+str(j) for key in ('joint','scalar') for j in range(4)]
            K+=['sharedpixel','sharedperm0','sharedperm1']
            poses={k:data[ds+'_'+k] for k in K if ds+'_'+k in data}
            t=poses['base'][:,0]
            clock=np.median(np.diff(t))
            def deviation(a,b):
                np.testing.assert_array_equal(a[:,0],b[:,0])
                return float(np.linalg.norm(a[:,1:4]-b[:,1:4],axis=1).max())
            stats=checks[ds]=dict(base_repeat_m=deviation(poses['base'],poses['groups']))
            if 'bounded' in poses:
                stats['direct_vs_replay_m']=deviation(poses['bounded'],poses['local-pooled-schur'])
                stats['quat_max_abs']=float(abs(poses['bounded'][:,4:8]-poses['base'][:,4:8]).max())
            if 'local-own' in poses:
                stats['placebo_vs_replay_m']=deviation(poses['local-own'],poses['local-pooled-schur'])
            if 'shared' in poses and ds in ('m3ed','rosario'):
                with zipfile.ZipFile(here.parent/'usage/measured.zip') as z:
                    pooled=read_poses(z,'u1/'+ds+'-pooled/')[:,:8]
                stats['shared_group_m']=deviation(poses['shared-a'],poses['groups'])
                stats['shared_pooled_m']=deviation(poses['shared-b'],pooled)
                stats['shared_vs_offline_m']=deviation(poses['shared'],combine(poses['groups'],pooled,'body'))
            if complete:
                assert 'bounded' in poses
                assert 'shared' in poses
                assert ds!='m3ed' or {'sharedpixel','sharedperm0','sharedperm1'}.issubset(poses)
                assert ds not in ('m3ed','winter') or 'local-own' in poses
            positions={k:p[:,1:4]+Rotation.from_quat(p[:,4:8]).apply(lever) for k,p in poses.items()}
            summary={}
            # A common rotation fitted on the no-spread stream, applied to all
            # local motion vectors. Preserve any orientation compensation.
            ref=np.column_stack([np.interp(t,gt[:,0],col) for col in gt[:,1:4].T])
            supported=(t>=gt[0,0])&(t<=gt[-1,0])
            x,y=positions['base'][supported],ref[supported]
            align,_=Rotation.align_vectors(y-y.mean(0),x-x.mean(0))
            for k,xyz in positions.items():
                m=rows[ds,k]
                j=jobs.get((ds,k),{})
                summary[k]=dict(ds=ds,variant=k,poses=len(t),matches=m['matches'],ape_m=m['ape_m'],hz=(len(t)-1)/(t[-1]-t[0]),
                    fps=j.get('fps',''),peak_mib=j.get('peak_mib',''),p95_compute_ms=j.get('p95_compute_ms',''),
                    second_diff_p95_mm=1000*np.percentile(np.linalg.norm(np.diff(xyz,n=2,axis=0),axis=1),95))
            pairs=[('full','local-pooled-schur'),('base','local-unit-schur'),('local-unit-schur','local-pixel-schur'),('local-pixel-schur','local-pooled-schur'),('local-unit-schur','local-pooled-schur'),('full','shared'),('sharedpixel','shared'),('sharedperm0','shared'),('sharedperm1','shared')]
            for duration,seconds in [('frame',clock),('05s',.5),('2s',2.),('5s',5.),('10s',10.)]:
                a,b,reference_length=synchronized(t,gt,seconds)
                errors={}
                vector={}
                for k,xyz in positions.items():
                    err=np.abs(np.linalg.norm(xyz[b]-xyz[a],axis=1)-reference_length)
                    errors[k]=err
                    vector[k]=np.linalg.norm(align.apply(xyz[b]-xyz[a])-(ref[b]-ref[a]),axis=1)
                    summary[k]['vector_'+duration+'_mm']=1000*vector[k].mean()
                    summary[k]['mean_'+duration+'_mm']=1000*err.mean()
                    summary[k]['p95_'+duration+'_mm']=1000*np.percentile(err,95)
                for key in ('joint','scalar'):
                    if 'local-own' in positions:
                        vector[key]=np.mean([vector['local-'+key+str(i)] for i in range(4)],axis=0)
                        errors[key]=np.mean([errors['local-'+key+str(i)] for i in range(4)],axis=0)
                for src,dst in pairs+[('joint','local-own'),('scalar','local-own')]:
                    if src in errors and dst in errors:
                        comparisons.append(dict(ds=ds,baseline=src,candidate=dst,duration=duration,
                            period_s=float(np.median(t[b]-t[a])),vector_gain_mm=float(1000*(vector[src]-vector[dst]).mean()),**blocks(t[a],errors[src]-errors[dst])))
            values.extend(summary.values())
            print(ds,stats)
            for k,m in summary.items():
                if k in ('full','local-unit-schur','local-pooled-schur','bounded','shared'):
                    print(k,*[round(m['mean_'+s+'_mm'],3) for s in ('frame','05s','2s','5s','10s')],round(m['second_diff_p95_mm'],2))
    write_csv(here/'summary.csv',values)
    write_csv(here/'effects.csv',comparisons)
    (here/'checks.json').write_text(json.dumps(checks,indent=2,allow_nan=False))

if __name__=='__main__':run()
