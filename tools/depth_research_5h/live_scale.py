"""Synchronous sparse-stereo windows and append-only metric scale correction.

No pose reference is loaded. Completed stereo windows change future increments.
The M3ED +1.5px prior is inherited from the earlier rig-specific calibration.
"""
import csv,json,time
from pathlib import Path
import cv2
import numpy as np
import yaml
from stereo_core import temporal,match_sparse,gyro_between,fixed_rotation,refine,DisparityCalibrator


class SparseWindows:
    def __init__(self,case,out):
        assert case['key']=='m3ed','This adapter is verified only for M3ED'
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.root=Path(case['stereo_source']);cal=yaml.safe_load((self.root/'intrinsics.yaml').read_text())
        self.K=np.array([[cal['fx'],0,cal['cx']],[0,cal['fy'],cal['cy']],[0,0,1.]])
        self.fb=cal['fx']*cal['baseline_m']
        side=json.loads(Path(case['imu_sidecar']).read_text());self.ic=np.asarray(side['T_imu_cam']);self.ci=np.linalg.inv(self.ic)
        self.imu=open(side['imu_csv']);self.pending=self._next();self.samples=[]
        self.grid={}
        for cam in ('cam0','cam1'):
            with (self.root/'mav0'/cam/'data.csv').open() as f:
                self.grid[cam]=[(int(r[0]),r[1]) for r in csv.reader(f) if r and not r[0].startswith('#')]
        assert [x[0] for x in self.grid['cam0']]==[x[0] for x in self.grid['cam1']]
        self.start=None;self.next_start=0.;self.active=None;self.completed=[];self.cost=[]
        self.calibrator=DisparityCalibrator(1.5)
        self.log=(self.out/'stereo_windows.jsonl').open('w',buffering=1)

    def _next(self):
        for line in self.imu:
            if not line.strip() or line.startswith('#'):continue
            r=np.fromstring(line,sep=',');return np.r_[r[0]*1e-9,r[1:4]@self.ic[:3,:3]]
        return None

    def images(self,k,t):
        stamp=self.grid['cam0'][k][0]*1e-9
        assert abs(stamp-t)<1e-7,(k,stamp,t)
        pair=[cv2.imread(str(self.root/'mav0'/cam/'data'/self.grid[cam][k][1]),0) for cam in ('cam0','cam1')]
        if any(x is None for x in pair):raise OSError('Missing stereo image')
        return pair

    def consume(self,k,t):
        clock=time.perf_counter()
        if self.start is None:self.start=t
        while self.pending is not None and self.pending[0]<=t:
            self.samples.append(self.pending);self.pending=self._next()
        # A bounded past-only buffer covers one window plus a previous gyro sample.
        keep=t-2.5
        while len(self.samples)>2 and self.samples[1][0]<keep:self.samples.pop(0)
        relative=t-self.start
        if self.active is None and relative+1e-9>=self.next_start:
            left,right=self.images(k,t)
            self.active=dict(start=t,last=t,left=left,right=right,pose=np.eye(4),counts=[],usable=True,cost=0.)
            self.next_start+=9.
        elif self.active is not None:
            a=self.active;left,right=self.images(k,t)
            p,q=temporal(a['left'],left,selection='grid',max_corners=240)
            d0=match_sparse(a['left'],a['right'],p);d1=match_sparse(left,right,np.rint(q))
            samples=np.asarray(self.samples)
            R=gyro_between(a['last'],t,samples[:,0],samples[:,1:])
            init,_=fixed_rotation(p,q,d0,self.K,self.fb,R,bias=1.5)
            stats=np.full(6,np.nan)
            motion,n=refine(p,q,d0,d1,self.K,self.fb,R,init,stats,bias=1.5)
            bias=1.5+.5*(self.calibrator.bias()-1.5)
            if motion is not None and abs(bias-1.5)>1e-9:
                motion,n=refine(p,q,d0,d1,self.K,self.fb,R,init,bias=bias)
            self.calibrator.observe(stats)
            if motion is None:a['usable']=False
            else:a['pose']=a['pose']@motion
            a.update(last=t,left=left,right=right);a['counts'].append(n)
            a['cost']+=time.perf_counter()-clock
            if t-a['start']>=1.8-1e-8:
                chord=float(np.linalg.norm((a['pose']@self.ci)[:3,3]-self.ci[:3,3]))
                row=dict(start=a['start'],end=t,metres=chord,available=t,usable=a['usable'],min_inliers=min(a['counts']),steps=len(a['counts']),cpu_wall_s=a['cost'],max_camera_time_used=t,max_imu_time_used=float(samples[-1,0]),nominal_disparity_bias_px=1.5)
                self.log.write(json.dumps(row)+'\n')
                if a['usable']:self.completed.append(row)
                self.active=None
        elapsed=time.perf_counter()-clock;self.cost.append(elapsed)
        return elapsed

    def close(self):
        self.log.close();self.imu.close()
        (self.out/'stereo_resources.json').write_text(json.dumps(dict(total_wall_s=sum(self.cost),frame_p50_s=float(np.median(self.cost)),frame_p95_s=float(np.percentile(self.cost,95)),frame_max_s=max(self.cost),frames=len(self.cost),completed_valid_windows=len(self.completed),cadence_s=9,window_s=1.8,corners=240,synchronous=True,scope='fresh sparse stereo inside cached BA loop; SPCT3 inference excluded'),indent=2))


class ScaleFilter:
    def __init__(self,out):
        self.t=[];self.p=[];self.corrected=None;self.gain=1.;self.cursor=0
        self.file=Path(out).open('w',buffering=1);self.audit=Path(out).with_name('scale_updates.jsonl').open('w',buffering=1)

    def update(self,t,T,anchors):
        from scipy.spatial.transform import Rotation
        p=T[:3,3].copy()
        if self.corrected is None:self.corrected=p.copy()
        else:self.corrected+=self.gain*(p-self.p[-1])
        self.t.append(float(t));self.p.append(p)
        row=np.r_[t,self.corrected,Rotation.from_matrix(T[:3,:3]).as_quat()]
        self.file.write(' '.join(f'{v:.10f}' for v in row)+'\n')
        # This update is deliberately after emission: only the next step can use it.
        if len(self.t)<4:return
        ts=np.asarray(self.t);xyz=np.asarray(self.p)
        w=((ts[1:-1]-ts[:-2])/(ts[2:]-ts[:-2]))[:,None]
        ref=.5*(xyz[1:-1]+xyz[:-2]+w*(xyz[2:]-xyz[:-2]))
        while self.cursor<len(anchors):
            a=anchors[self.cursor]
            if a['end']>ts[-2]+1e-8 or a['available']>t:break
            self.cursor+=1
            if a['start']<ts[1] or a['end']>ts[-2]:continue
            endpoints=np.array([[np.interp(v,ts[1:-1],ref[:,i]) for i in range(3)] for v in (a['start'],a['end'])])
            own=float(np.linalg.norm(endpoints[1]-endpoints[0]))
            if min(own,a['metres'])<1.:continue
            proposal=a['metres']/own
            self.gain=float(np.exp(.5*np.log(self.gain)+.5*np.log(np.clip(proposal,.8,1.25))))
            self.audit.write(json.dumps(dict(applied_after=t,start=a['start'],end=a['end'],own_m=own,metric_m=a['metres'],proposal=proposal,gain=self.gain))+'\n')

    def close(self):self.file.close();self.audit.close()
