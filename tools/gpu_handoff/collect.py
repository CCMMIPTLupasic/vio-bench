"""Small JSON/CSV result index; never loads a model or invents absent metrics."""
import argparse,csv,json
from pathlib import Path


def collect(plan,root):
    root=Path(root);records=[]
    for job in plan:
        state=root/'job-state'/(job['id']+'.json')
        record=json.loads(state.read_text()) if state.exists() else {'status':'not_run'}
        row=dict(id=job['id'],kind=job['kind'],status=record['status'],wall_s=record.get('wall_s'),
                 error=record.get('error'),fingerprint=record.get('fingerprint'),logging_error=record.get('logging_error'),
                 clearml_task_id=record.get('clearml_task_id'))
        if record.get('argv') and record['argv']!=job['argv']:row['status']='stale_config'
        if row['status']=='done':
            if job['kind']=='raw':
                data=json.loads(Path(job['outputs'][0]).read_text())
                row.update({k:data.get(k) for k in ('device','gpu','GPU_jobs','tracker_wall_s','peak_allocated_bytes','geometry_valid_fraction')})
                row['metric_scope']='raw tracker, not VIO/APE'
            elif job['kind']=='native':
                data=json.loads(Path(job['outputs'][1]).read_text())
                row.update({k:data.get(k) for k in ('frames','wall_s','gpu','max_mem_gb','tracker','frontend')})
            elif job['kind']=='evaluation':
                data=json.loads(Path(job['outputs'][0]).read_text())
                row.update(common_samples=data['common_samples'],ape_rmse_m={k:v['ape_rmse_m'] for k,v in data['variants'].items()})
            elif job['kind']=='coordinate-analysis':
                data=json.loads(Path(job['outputs'][0]).read_text())
                row.update(coordinate_support=data['status'],eligible_tracks=data['eligible_tracks'],
                           image_offset_lag1=data['lag1'],image_offset_prediction=data['prediction'])
            elif job['kind']=='joint-reference':
                data=json.loads(Path(job['outputs'][1]).read_text())
                row.update(reference_mode=data['mode'],emitted_poses=data['emitted_poses'],joint_output_poses=data['joint_output_poses'],
                           CPU_wall_s=data['CPU_wall_s'],metric_scope='bounded CPU reference; APE only from separate evaluation')
        records.append(row)
    result=dict(schema=1,jobs=records,all_done=all(r['status']=='done' and not r['logging_error'] for r in records))
    root.mkdir(parents=True,exist_ok=True);(root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    fields=['id','kind','status','clearml_task_id','wall_s','tracker_wall_s','gpu','frames','peak_allocated_bytes','common_samples','ape_rmse_m','error']
    with (root/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(records)
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',required=True);a=ap.parse_args()
    root=Path(a.root);collect(json.loads((root/'plan.json').read_text())['jobs'],root)
