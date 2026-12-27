"""Rejoin every visible coordinate to its prediction time, including gaps."""
import os,numpy as np
from pathlib import Path
def run(key):
    a=np.load('inputs/'+key+'.npz');m=a['meta']
    s,t,pid,pred=(m[k].astype(int)for k in ('source','target','point_id','prediction'))
    N=len(m)
    stamps=np.full((N,6),-1,int)
    count=np.zeros(N,int)
    for path in sorted(Path(os.environ['CACHE']).glob('frame_*.npz')):
        end=int(path.stem.split('_')[-1])-1
        start=end-11
        if start<({'ct3':0,'pathA':35}.get(key,239)):continue
        ix=np.flatnonzero((s>=start)&(t<=end)&(end<=pred))
        if not len(ix):continue
        z=np.load(path)
        col=(s[ix]-start)//2*100+pid[ix]%100
        row=t[ix]-start
        q=z['queries'][0,col]
        np.testing.assert_array_equal(q[:,0],s[ix]-start)
        np.testing.assert_array_equal(q[:,1:],a['src'][ix])
        good=z['visibility'][0,row,col]>.5
        k=ix[good]
        np.testing.assert_array_equal(a['coords'][k,count[k]],z['tracks'][0,row[good],col[good]])
        stamps[k,count[k]]=end
        count[k]+=1
    np.testing.assert_array_equal(count,a['count'])
    np.testing.assert_array_equal(stamps[np.arange(N),count-1],pred)
    np.save('inputs/'+key+'-stamp',stamps)
if __name__=='__main__':
    for key in ('ct3','hold','inclusive'):run(key)
