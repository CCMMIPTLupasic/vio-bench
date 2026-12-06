"""Short real-input component contract test on CPU; not a VO quality run."""
import argparse
import json
import os
from pathlib import Path
import sys
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU check requires CUDA_VISIBLE_DEVICES empty')
    from clearml import Task
    task=Task.init(project_name='vio-bench',task_name='leapvo/analysis/frontend_component_cpu_20261106',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
    task.add_tags(['cpu-only','technical-preflight','HIG-115'])
    (a.out/'clearml_task_id.txt').write_text(task.id)
    task.connect({'CUDA_VISIBLE_DEVICES':'','CPU_threads':4,'frames_per_clip':2,'CoTracker_queries':4,'source_frame':333,'VO_quality_evaluation':False})
    try:
        import torch,cv2,numpy as np,importlib.util
        from frontends import balanced_points
        torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(0)
        sys.path.insert(0,str(a.assets/'vendor/cotracker'))
        from cotracker.predictor import CoTrackerPredictor
        predictor=CoTrackerPredictor(checkpoint=str(a.assets/'weights/scaled_offline.pth'),offline=True,v2=False).eval()
        path=a.assets/'vendor/superpoint/demo_superpoint.py';spec=importlib.util.spec_from_file_location('official_superpoint',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        detector=module.SuperPointFrontend(weights_path=str(a.assets/'vendor/superpoint/superpoint_v1.pth'),nms_dist=4,conf_thresh=.015,nn_thresh=.7,cuda=False)
        records=[]
        for ds,seq in [('rosario','sequence03'),('m3ed','tree_tunnel')]:
            root=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1')/ds/seq
            rows=[x.split(',')[1] for x in (root/'mav0/cam0/data.csv').read_text().splitlines() if x and not x.startswith('#')]
            images=[cv2.imread(str(root/'mav0/cam0/data'/rows[i]),0) for i in (333,334)]
            t=time.monotonic()
            with torch.inference_mode():points,_,_=detector.run(images[0].astype(np.float32)/255.)
            xy,valid,score=balanced_points(points.T,100,images[0].shape[1],images[0].shape[0])
            if valid.sum()<4:raise ValueError('Too few real query points for component check')
            queries=torch.from_numpy(np.column_stack([np.zeros(4),xy[valid][:4]])).float()[None]
            video=torch.from_numpy(np.stack(images)[:,None].repeat(3,axis=1)).float()[None]
            with torch.inference_mode():tracks,visibility=predictor(video=video,queries=queries,backward_tracking=True)
            assert tracks.shape==(1,2,4,2) and visibility.shape==(1,2,4)
            assert torch.isfinite(tracks).all()
            np.testing.assert_allclose(tracks[0,0].numpy(),queries[0,:,1:].numpy(),atol=1e-4)
            np.savez_compressed(a.out/f'{ds}_component.npz',queries=queries.numpy(),tracks=tracks.numpy(),visibility=visibility.numpy(),sp_xy=xy,sp_valid=valid,sp_score=score)
            cv2.imwrite(str(a.out/f'{ds}_sample.png'),images[0])
            records.append(dict(dataset=ds,SP_candidates=points.shape[1],valid_slots=int(valid.sum()),clip_wall_s=time.monotonic()-t))
        assert not torch.cuda.is_initialized()
        result=dict(status='passed',device='CPU',cuda_initialized=False,records=records,not_a_quality_result=True)
        (a.out/'component_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    except BaseException as e:
        import traceback
        (a.out/'error.txt').write_text(traceback.format_exc());task.mark_failed(status_reason=str(e)[:180]);raise
    finally:
        for f in a.out.iterdir():
            if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
        task.flush(wait_for_uploads=True);task.close()


if __name__=='__main__':main()
