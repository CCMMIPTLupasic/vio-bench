"""Clean primary results, alternative checks, and independently paired timing summaries."""
from overview import *
from extended import load,e,routes
from experiment_offset import independent
def readfile(path):
    with open(path) as f:return list(csv.DictReader(f))
def master():
    out=[]
    for n in routes:
        a=load(n);base=e.score(a,a['live'])
        ref=np.load('paths/'+n+'-release-extended20.npz')['p'];r=e.score(a,ref)
        record=readfile('release-'+n+'.csv')[1]
        assert int(record['paired'])==r['paired']==base['paired'] and int(record['poses'])==len(ref)
        u,v=independent(a,ref)
        assert abs(v-r['ape'])<1e-8 and u==r['paired']
        np.testing.assert_array_equal(a['live'][:,0],ref[:,0])
        cn=[float(x['delta']) for x in readfile('cold-'+n+'.csv') if x['cap']=='0.2']
        assert len(cn)==10
        out.append(dict(route=n,poses=len(ref),paired=r['paired'],start_s=ref[0,0],end_s=ref[-1,0],duration_s=np.ptp(ref[:,0]),base_m=base['ape'],guard_m=r['ape'],pct=100*(r['ape']/base['ape']-1),base_p95=base['p95'],guard_p95=r['p95'],old_along=base['along10'],new_along=r['along10'],old_across=base['across10'],new_across=r['across10'],cold_min=min(cn),cold_max=max(cn),num_cold_1pct=sum(y<-1 for y in cn)))
    save('main.csv',out)
    folder_data('spot',36);folder_data('rescue',65);folder_data('gate_camera',384)
    folder_data('yaw',156);folder_data('contrast',45)
    folder_data('contrast_camera',120)
    print('main',sum(x['poses'] for x in out),sum(x['paired'] for x in out))
def gated():
    data=[]
    for f in sorted(Path('smooth').glob('*.json')):
        rows=json.loads(f.read_text());data.extend(rows)
    assert len(data)==1536*4
    save('smooth-full.csv',data)
    groups=defaultdict(list)
    for x in data:
        for k in ('ALL',x['kind']):groups[k,x['method']].append(x['pct'])
    summary=[]
    for (k,v),r in sorted(groups.items()):
        x=np.array(r)
        summary.append(dict(kind=k,method=v,total=len(x),win5=int((x< -5).sum()),loss5=int((x>5).sum()),median=np.median(x),p95=np.percentile(x,95),worst=x.max()))
        if v in ('standard','motion4'):print(k,v,len(x),sum(x< -5),sum(x>5),np.round(np.percentile(x,[50,95,100]),2))
    save('smooth-summary.csv',summary)
def timed():
    rows=folder_data('paced',44);out=[]
    for mode in ('base','guard','rescue20','contrast'):
        ds=[r for r in rows if r['mode']==mode];values=[]
        for r in ds:
            v=np.load('paced/'+r['route']+'-'+mode+'.npy');assert len(v)==int(r['frames'])==v[:,6].sum()
            assert np.allclose(np.diff(v[:,1]),.12,rtol=0.,atol=1.e-6)
            values.append(v)
        ms=np.vstack(values)
        latency=np.repeat(ms[:,5],ms[:,6].astype(int))+(np.repeat(ms[:,1],ms[:,6].astype(int))-ms[:,1])*1.e3
        out.append(dict(mode=mode,frames=len(ms),duration=sum(float(r['source_s']) for r in ds),mean_ms=ms[:,4].mean(),med_ms=np.median(ms[:,4]),p95_ms=np.percentile(ms[:,4],95),peak_ms=ms[:,4].max(),latency_med=np.median(latency),latency_p95=np.percentile(latency,95),latency_max=latency.max(),late=int((ms[:,5]>120.).sum()),max_last_ms=max(float(r['end_ms']) for r in ds)))
        print(mode,[round(v,3) for v in list(out[-1].values())[1:]])
    save('paced-summary.csv',out)
if __name__=='__main__':
    master()
    if '--basic' not in sys.argv:gated()
    if len(sys.argv)==1:timed()
