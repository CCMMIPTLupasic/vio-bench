from replay_transfer import *
def main():
    n='city';v,ref=dataset(n)
    out={}
    for tag,a,b in [('inside','base','softpoint'),('outside','softpoint','base')]:
        x=v[a].copy();x[790:800]=v[b][790:800]
        u,tr=poses(ref,x,RobustTurn(rate_correction=value()))
        pred=np.load('cache/city.npz')
        base='base' if tag=='inside' else 'weight'
        np.testing.assert_array_equal(u[:791],pred[base+'_us'][:791])
        print(tag,'maximum correction change (degrees)',np.rad2deg(abs(tr[1:]-pred[base+'_angle'])).max())
        out[tag+'_us']=u;out[tag+'_angle']=tr
    for d in ('isolate','paths_iso'):Path(d).mkdir(exist_ok=True)
    np.savez_compressed('isolate/city.npz',**out)
    rows=run_one('city',source='isolate',dest='paths_iso')
    save('isolated.csv',rows)
if __name__=='__main__':main()
