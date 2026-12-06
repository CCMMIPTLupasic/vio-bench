"""Read back per-attempt status and original metric/setup artifact hashes."""
import concurrent.futures,hashlib,json
from pathlib import Path
from clearml import Task
R=Path(__file__).resolve().parents[2];D=R/'results/depth-mechanism-ablation-20261205'


def verify(path):
 result=json.loads(path.read_text());task=Task.get_task(task_id=result['task_id']);artifacts=task.artifacts
 assert task.status=='completed',(task.id,task.status)
 assert {'run-bundle','metrics','setup'}<=artifacts.keys(),(task.id,list(artifacts))
 for name,file in [('metrics',path),('setup',path.parent.parent/'setup.json')]:
  assert artifacts[name].hash==hashlib.sha256(file.read_bytes()).hexdigest(),(task.id,name)
 return dict(case=result['case'],variant=result['variant'],mode=result['mode'],task_id=task.id,status=task.status,metrics_and_setup_SHA256_verified=True,bundle_size=artifacts['run-bundle'].size)


if __name__=='__main__':
 paths=sorted((D/'gpu/jobs').glob('*/*/*/result.json'))
 with concurrent.futures.ThreadPoolExecutor(4) as pool:rows=list(pool.map(verify,paths))
 result=dict(attempts=len(rows),fulls=sum(r['mode']=='full' for r in rows),smokes=sum(r['mode']=='smoke' for r in rows),runs=rows,scope='Read-only ClearML server metadata; exact original JSON bytes, not scalar-event quota or new inference')
 (D/'clearml-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='runs'}))
