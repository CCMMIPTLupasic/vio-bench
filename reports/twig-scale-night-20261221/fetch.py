"""Reproduce the exact stereo frames used by TWIG. Read only image ranges and IMU."""
from pathlib import Path
import hashlib,sys,json,time,shutil,traceback
import cv2,numpy as np,h5py
from ranges import Remote,source,ThreadPoolExecutor
from stereo_rect import maps,rect_geometry
cv2.setNumThreads(1)
names={'sand':'car_forest_sand_1','ponds':'car_forest_into_ponds_short','city':'car_urban_day_ucity_small_loop'}
def get(n):
    p=Path('frames')/n
    p.mkdir(parents=True,exist_ok=True)
    metadata=json.loads(Path(n+'-input.json').read_text())
    url=source(names[n])+'_data.h5'
    assert url==metadata['url']
    print(n,time.ctime(),'opening',flush=True)
    r=Remote(url)
    assert r.etag==metadata['etag'] and r.size==metadata['input_size']
    with h5py.File(r,'r') as f:
        o=f['ovc']
        a0,a1=metadata['left'],metadata['right']
        T=np.asarray(metadata['T_P_imu'])
        geom=rect_geometry(dict(cam0=a0,cam1=a1,T_imu_cam0=np.linalg.inv(T)@a0['T_P_cam'],T_imu_cam1=np.linalg.inv(T)@a1['T_P_cam']))
        K=np.array([[geom['fx'],0,geom['cx']],[0,geom['fy'],geom['cy']],[0,0,1.]])
        idx=np.arange(5400,8400,3) if n=='city' else np.arange(0,len(o['ts']),3)
        assert len(idx)==metadata['n']
        stamp=np.asarray(o['ts'])[idx]*1e-6
        ts=np.array(o['imu/ts']).astype(np.int64)
        acc=np.array(o['imu/accel']);gyr=np.array(o['imu/omega'])
        ok=(ts>=round(stamp[0]*1.e6)-1000000)&(ts<=round(stamp[-1]*1.e6)+1120000)&np.isfinite(acc).all(1)&np.isfinite(gyr).all(1)
        t,ix=np.unique(ts[ok],return_index=True)
        np.savez_compressed(p/'imu.npz',clock=stamp,T=geom['T_imu_rect'],K=K,stamps=t*1.e-6,rates=gyr[ok][ix],acc=acc[ok][ix],fb=geom['fx']*geom['baseline'])
        print(n,len(idx),stamp[[0,-1]],r.bytes,flush=True)
        cams=[]
        for j,side in enumerate(('left','right')):
            h=o[side+'/data']
            assert h.chunks==(1,800,1280,1)
            rect=maps((a0,a1)[j],geom['R'+str(j)],K,(640,400))
            cams.append((h,rect))
        hashes=[hashlib.sha256(),hashlib.sha256()]
        r.pending={}
        with ThreadPoolExecutor(max_workers=4) as pool:
            def schedule(i):
                if i>=len(idx):return
                for j,(h,_) in enumerate(cams):
                    fn=p/f'{i:05d}-{j}.png'
                    if fn.is_file() and cv2.imread(str(fn),0) is not None:continue
                    ch=h.id.get_chunk_info_by_coord((int(idx[i]),0,0,0))
                    key=ch.byte_offset,ch.size
                    r.pending[key]=pool.submit(r.read_at,*key)
            for i in range(6):schedule(i)
            for i,k in enumerate(idx):
                if i%50==0:
                    print(time.strftime('%H:%M:%S'),n,i,len(idx),len(r.pending),r.bytes//2**20,flush=True)
                    assert len(r.pending)<=14 and r.bytes<3800*2**20 and shutil.disk_usage(p).free>10*2**30
                for j,(h,rect) in enumerate(cams):
                    fn=p/f'{i:05d}-{j}.png'
                    if not fn.is_file() or cv2.imread(str(fn),0) is None:
                        raw=h[int(k),:,:,0]
                        frame=cv2.remap(raw,*rect,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                        assert frame.shape==(400,640)
                        data=cv2.imencode('.png',frame)[1].tobytes()
                        tmp=fn.with_suffix('.part')
                        tmp.write_bytes(data);tmp.replace(fn)
                    hashes[j].update(fn.read_bytes())
                schedule(i+6)
        actual=[u.hexdigest() for u in hashes]
        (p/'hashes.json').write_text(json.dumps(actual))
        print(n,'camera hashes match',actual==metadata['cam_hashes'],actual,flush=True)
        assert actual==metadata['cam_hashes']
if __name__=='__main__':
    for n in sys.argv[1:]:
        try:get(n)
        except Exception:traceback.print_exc()
