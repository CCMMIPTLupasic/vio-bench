"""In-loop emitter: one camera event, past-only gyro, append-only pose files."""
import json
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from heading import OnlineHeading


class Observer:
    def __init__(self,case,start_time,out):
        self.case=case;self.out=Path(out);self.out.mkdir(exist_ok=True,parents=True)
        side=json.loads(Path(case['imu_sidecar']).read_text())
        self.ic=np.array(side['T_imu_cam']);self.ci=np.linalg.inv(self.ic)
        up=self.ic[:3,:3]@np.array([0,-1,0.])
        self.axis_source='initial rectified camera -Y; physical vertical unverified'
        if case['key']=='terrasentia':
            tf=json.loads(Path(case['calibration']).read_text())
            mats={(v['parent'],v['child']):np.array(v['T_parent_child']) for v in tf['recorded_TF']}
            names=['base_link','zed2_base_link','zed2_camera_center','zed2_left_camera_frame','zed2_imu_link'];bi=np.eye(4)
            for parent,child in zip(names,names[1:]):bi=bi@mats[parent,child]
            up=bi[:3,:3].T@np.array([0,0,1.]);self.axis_source='recorded chassis base_link +Z through TF'
        self.core=OnlineHeading(start_time,self.ic,up)
        self.imu=open(side['imu_csv']);self.pending=self._next()
        self.files={}
        for name in ('visual','heading','full_gyro'):
            folder=self.out/name;folder.mkdir(exist_ok=True)
            self.files[name]=(folder/'traj_tum.txt').open('w',buffering=1)
        self.events=(self.out/'events.jsonl').open('w',buffering=1)
        self.origin=time.perf_counter();self.start=start_time;self.frames=0;self.emitted=0;self.lag=[];self.first=None

    def _next(self):
        for line in self.imu:
            if not line.strip() or line.startswith('#'):continue
            row=np.fromstring(line,sep=',');return float(row[0]/1e9),row[1:4]
        return None

    def observe(self,frame,t,camera_pair,frame_wall_s):
        while self.pending is not None and self.pending[0]<=t:
            self.core.push_imu(*self.pending);self.pending=self._next()
        body=camera_pair@self.ci
        result=self.core.update(t,None,body[-1])
        elapsed=time.perf_counter()-self.origin;lag=elapsed-(t-self.start)
        self.frames+=1;self.lag.append(lag)
        event=dict(frame=int(frame),timestamp_s=float(t),max_camera_frame_used=int(frame),
            max_imu_time_used_s=self.core.latest_imu,frame_compute_s=frame_wall_s,
            elapsed_processing_s=elapsed,backlog_against_input_clock_s=lag,emitted=result is not None)
        if result is not None:
            if self.first is None:self.first=float(t)
            for name,fp in self.files.items():
                T=result[name]
                if self.case['output_frame']=='camera':T=T@self.ic
                row=np.r_[t,T[:3,3],Rotation.from_matrix(T[:3,:3]).as_quat()]
                fp.write(' '.join(f'{x:.10f}' for x in row)+'\n')
            self.emitted+=1;event['bias_source']=result['bias_source']
        self.events.write(json.dumps(event)+'\n')

    def close(self):
        for f in self.files.values():f.close()
        self.events.close();self.imu.close()
        result=dict(causal=True,as_emitted=True,history_rewritten=False,full_route_optimization=False,
            future_camera_or_imu_used=False,accelerometer_used=False,frames=self.frames,emitted_frames=self.emitted,
            first_emission_sensor_time_s=self.first,declared_startup_s=self.core.warmup,
            gyro_bias_source=self.core.bias_source,gyro_bias_rad_s=self.core.bias.tolist() if self.core.bias is not None else None,
            active_gyro_buffer_peak=self.core.peak_buffer_samples,heading_axis=self.axis_source,
            max_backlog_s=max(self.lag),last_backlog_s=self.lag[-1],
            processing_wall_s=time.perf_counter()-self.origin,
            output_semantics='append-only current poses; startup interval omitted, no retrospective correction')
        (self.out/'online-summary.json').write_text(json.dumps(result,indent=2)+'\n')
        return result
