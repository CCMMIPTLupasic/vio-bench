"""Prepare private in-loop sparse-scale variants, never alter active controls."""
import ast,hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent
code='import cv2\nimport numpy as np\nfrom scipy.spatial.transform import Rotation\nLK=dict(winSize=(21,21),maxLevel=3,criteria=(3,30,.01))\n'
sources={}
for filename,names in [('stereo_odometry.py',('temporal','match_sparse','points3d','gyro_between','fixed_rotation')),('joint_stereo.py',('refine','DisparityCalibrator'))]:
    text=(H/'donor'/filename).read_text();sources[filename]=hashlib.sha256(text.encode()).hexdigest()
    for node in ast.parse(text).body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names:code+=ast.get_source_segment(text,node)+'\n\n'
code='from collections import deque\n'+code
(H/'stereo_core.py').write_text(code)
for base in ('all','late'):
    src=H/'jobs/m3ed'/base;job=H/'jobs/m3ed'/('live_'+base);job.mkdir(exist_ok=True)
    for name in ('entry.py','case.json','temporal_depth_birth_only.py'):shutil.copyfile(src/name,job/name)
    setup=json.loads((src/'setup.json').read_text());setup['variant']='live_'+base
    cmd=setup['command'];cmd[5]=str(job/'entry.py');cmd[cmd.index('--out')+1]=str(job/'full')
    setup.update(live_scale=dict(period_s=9,window_s=1.8,corners=240,nominal_disparity_bias_px=1.5,calibration='past-only shrunk four-view self-calibration from donor; no GT read',gain='alpha.5 absoluteproposalclip.8..1.25, minchords1m; centered3pose endpoints after right neighbor; next increment only',donor_commit='2b11bb72bf9d3a19d1aaba0fd8efd9a1df556bbc',donor_sha256=sources),timing='fresh sparse stereo synchronously inside cached SPCT3 BA; excludes NN frontend inference')
    (job/'setup.json').write_text(json.dumps(setup,indent=2))
    observer=(H/'gyro_observer.py').read_text()
    needle='        self.origin=time.perf_counter();'
    assert observer.count(needle)==1
    observer=observer.replace(needle,"        from live_scale import SparseWindows,ScaleFilter\n        self.sparse=SparseWindows(case,self.out/'sparse_scale')\n        (self.out/'heading_scaled').mkdir(exist_ok=True)\n        self.scale_filter=ScaleFilter(self.out/'heading_scaled/traj_tum.txt')\n"+needle)
    needle='    def observe(self,frame,t,camera_pair,frame_wall_s):\n'
    observer=observer.replace(needle,needle+'        sparse_wall=self.sparse.consume(frame,t)\n        frame_wall_s+=sparse_wall\n')
    needle="            self.emitted+=1;event['bias_source']=result['bias_source']"
    assert observer.count(needle)==1
    observer=observer.replace(needle,"            scaled_input=result['heading']\n            if self.case['output_frame']=='camera':scaled_input=scaled_input@self.ic\n            self.scale_filter.update(t,scaled_input,self.sparse.completed)\n"+needle)
    observer=observer.replace('    def close(self):\n','    def close(self):\n        self.sparse.close();self.scale_filter.close()\n')
    compile(observer,str(job/'gyro_observer.py'),'exec');(job/'gyro_observer.py').write_text(observer)
(H/'live-prepared.json').write_text(json.dumps(dict(donor=sources,variants=['live_all','live_late']),indent=2))
print('Prepared two private live stereo scale variants')
