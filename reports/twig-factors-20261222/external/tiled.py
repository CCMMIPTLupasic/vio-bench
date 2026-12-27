"""Decode M3ED Sand2 temporal tiles without downloading the whole HDF5 file."""
from ranges import Remote,source
from heldout import additional,calib,rect_geometry,maps
import numpy as np,h5py,cv2,sys,hashlib,time,shutil,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
n='sand2'
name=additional[n];url=source(name)+'_data.h5';p=Path('frames')/n
assert (p/'imu.npz').exists()
s=np.load(p/'imu.npz')
def read_tiles():
    r=Remote(url);r.limit=3*2**30
    with h5py.File(r,'r')as f:
        o=f['ovc'];clock=o['ts'][:]*1.e-6;idx=clock.searchsorted(s['clock'])
        np.testing.assert_array_equal(clock[idx],s['clock'])
        a0,a1=calib(o['left']),calib(o['right'])
        T=np.asarray(o['imu/calib/T_to_prophesee_left'])
        geom=rect_geometry(dict(cam0=a0,cam1=a1,T_imu_cam0=np.linalg.inv(T)@a0['T_P_cam'],T_imu_cam1=np.linalg.inv(T)@a1['T_P_cam']))
        total=0
        for j,side in enumerate(('left','right')):
            h=o[side+'/data'];assert h.chunks==(86,25,80,1)
            rect=maps((a0,a1)[j],geom['R'+str(j)],s['K'],(640,400))
            for k in np.unique(idx//86):
                ii=np.flatnonzero(idx//86==k)
                if all((p/f'{i:05d}-{j}.png').exists()for i in ii):continue
                chunks=[]
                for x in range(0,800,25):
                    for y in range(0,1280,80):
                        c=h.id.get_chunk_info_by_coord((int(k)*86,x,y,0))
                        chunks.append((c.byte_offset,c.size))
                groups=[]
                for b,l in sorted(chunks):
                    if groups and b-groups[-1][1]<8192 and b+l-groups[-1][0]<8*2**20:
                        groups[-1][1]=b+l
                    else:groups.append([b,b+l])
                size=sum(b-a for a,b in groups);print(side,k,len(groups),size,sum(x[1] for x in chunks),flush=True)
                total+=size
                if 'inspect'in sys.argv:continue
                assert shutil.disk_usage(p).free>10*2**30 and total<3*2**30
                with ThreadPoolExecutor(max_workers=3)as pool:
                    buf=list(pool.map(lambda z:r.read_at(z[0],z[1]-z[0]),groups))
                r.pending={}
                for b,l in chunks:
                    i=next(i for i,(start,end)in enumerate(groups)if start<=b<end)
                    pos=b-groups[i][0];r.pending[(b,l)]=Buf(memoryview(buf[i])[pos:pos+l])
                frames=h[k*86:(k+1)*86,:,:,0]
                for i in ii:
                    tmp=(p/f'{i:05d}-{j}.part')
                    x=cv2.remap(frames[idx[i]%86],*rect,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                    tmp.write_bytes(cv2.imencode('.png',x)[1].tobytes());tmp.replace(tmp.with_suffix('.png'))
                assert len(r.pending)==0
                del buf,frames
        print(total,flush=True)
        if 'inspect'in sys.argv:return
        hashes=[hashlib.sha256(),hashlib.sha256()]
        for i in range(len(idx)):
            for j in range(2):hashes[j].update((p/f'{i:05d}-{j}.png').read_bytes())
        meta=dict(name=name,url=url,start=int(idx[0]),end=int(idx[-1]),n=len(idx),etag=r.etag,ref_hash=None,cam_hashes=[s.hexdigest()for s in hashes])
        (p/'unlabeled.json').write_text(json.dumps(meta))
class Buf:
    def __init__(self,x):self.x=x
    def result(self):return self.x
if __name__=='__main__':read_tiles()
