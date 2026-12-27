from depth import *
def calculate():
    e=dict(np.load('joint_points.npz'))
    d=dict(np.load('points.npz'));ref=d['ref']
    np.testing.assert_allclose(e['klt'],d['stereo'])
    rows=[]
    for group in ('all','car','spot',*names):
        spot=np.char.startswith(d['route'],'spot')
        q=dict(all=np.ones(len(spot),bool),car=~spot,spot=spot).get(group,d['route']==group)
        mask=q&np.isfinite(ref)&np.isfinite(e['shared'])&(d['stereo']>0)
        for key,z in e.items():
            assert np.all(np.isfinite(z[mask])&(z[mask]>0))
            err=abs(ref[mask]/z[mask]-1)
            other=abs(ref[mask]/e['shared'][mask]-1)
            rows.append(dict(group=group,method='stereo' if key=='klt' else key,N=len(err),median_rel=np.median(err),
                q90_rel=np.sort(err)[int(.90*(len(err)-1))],within10=np.mean(err<=.1),within20=np.mean(err<=.2),
                improved_over_shared=np.mean(err<other-1.e-9),mae_disp=abs(z[mask]-ref[mask]).mean()))
    save('joint_metrics',rows)
if __name__=='__main__':calculate()
