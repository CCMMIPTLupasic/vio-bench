"""Fetch two predetermined M3ED held-out intervals with IMU. Store GT separately."""
from fetch import *
import io,requests
from scipy.spatial.transform import Rotation
from datetime import datetime
additional={'long':'car_forest_into_ponds_long','penno':'car_urban_day_penno_small_loop'}
def calib(g):
    c=g['calib']
    return dict(model=c['camera_model'][()].decode(),distortion_model=c['distortion_model'][()].decode(),intrinsics=c['intrinsics'][()].tolist(),distortion=c['distortion_coeffs'][()].tolist(),resolution=c['resolution'][()].tolist(),T_P_cam=c['T_to_prophesee_left'][()].tolist())
def get_more(n):
    p=Path('frames')/n;p.mkdir(parents=True,exist_ok=True)
    name=additional[n];url=source(name)+'_data.h5'
    print(n,time.ctime(),'opening',flush=True)
    r=Remote(url)
    with h5py.File(r,'r') as f:
        o=f['ovc']
        a0,a1=calib(o['left']),calib(o['right'])
        T=np.asarray(o['imu/calib/T_to_prophesee_left'])
        geom=rect_geometry(dict(cam0=a0,cam1=a1,T_imu_cam0=np.linalg.inv(T)@a0['T_P_cam'],T_imu_cam1=np.linalg.inv(T)@a1['T_P_cam']))
        K=np.array([[geom['fx'],0,geom['cx']],[0,geom['fy'],geom['cy']],[0,0,1.]])
        full=np.arange(0,len(o['ts']),3);lo=max(0,(len(full)-901)//2)
        idx=full[lo:lo+901]
        stamp=np.asarray(o['ts'])[idx]*1e-6
        ts=np.array(o['imu/ts']).astype(np.int64)
        acc=np.array(o['imu/accel']);gyr=np.array(o['imu/omega'])
        ok=(ts>=round(stamp[0]*1.e6)-1000000)&(ts<=round(stamp[-1]*1.e6)+1120000)&np.isfinite(acc).all(1)&np.isfinite(gyr).all(1)
        t,ix=np.unique(ts[ok],return_index=True)
        np.savez_compressed(p/'imu.npz',clock=stamp,T=geom['T_imu_rect'],K=K,stamps=t*1.e-6,rates=gyr[ok][ix],acc=acc[ok][ix],fb=geom['fx']*geom['baseline'])
        print(n,len(idx),stamp[[0,-1]],r.bytes,flush=True)
        resp=requests.get(source(name)+'_pose_gt.h5',timeout=70)
        resp.raise_for_status()
        assert len(resp.content)<32*2**20
        with h5py.File(io.BytesIO(resp.content),'r') as gt:
            body=np.linalg.inv(gt['Cn_T_C0'][:])@T
            np.savez_compressed(p/'reference.npz',gt=np.c_[gt['ts'][:]*1.e-6,body[:,:3,3],Rotation.from_matrix(body[:,:3,:3]).as_quat()])
        meta=dict(name=name,url=url,start=int(idx[0]),end=int(idx[-1]),n=len(idx),etag=r.etag,ref_hash=hashlib.sha256(resp.content).hexdigest())
        cams=[]
        for j,side in enumerate(('left','right')):
            h=o[side+'/data']
            assert h.chunks==(1,800,1280,1)
            rect=maps((a0,a1)[j],geom['R'+str(j)],K,(640,400))
            cams.append((h,rect))
        hashes=[hashlib.sha256(),hashlib.sha256()]
        r.pending={}
        with ThreadPoolExecutor(max_workers=3) as pool:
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
                    assert len(r.pending)<=14 and r.bytes<2200*2**20 and shutil.disk_usage(p).free>10*2**30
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
        meta['cam_hashes']=[u.hexdigest() for u in hashes]
        (p/'metadata.json').write_text(json.dumps(meta))
        print(n,'saved',meta,flush=True)
if __name__=='__main__':
    for n in sys.argv[1:]:
        try:get_more(n)
        except Exception:traceback.print_exc()
