from depth_model import *
def main():
    rows=[]
    for n in cars:
        d=data(n);z=d['Z'];cent=d['center'];mask=np.isfinite(cent)
        v=np.load('depth/'+n+'-means.npy')
        np.testing.assert_allclose(v[:,1],d['avg5'],atol=1.e-4)
        for k,r in enumerate((0,2,5,10,20)):
            val=cent if k==0 else v[:,k-1]
            err=d['fb']/val/z-1
            assert np.isfinite(err[mask]).all()
            for group,m in [('paired',mask),('sync10',mask&(abs(d['dt'])<.01)),('missing',~mask&np.isfinite(err))]:
                if not m.any():continue
                rows.append(dict(route=n,group=group,r=r,N=m.sum(),bias=err[m].mean(),**stats(abs(err[m]))))
    save('depth_radii',rows)
if __name__=='__main__':main()
