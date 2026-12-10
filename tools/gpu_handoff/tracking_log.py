"""ClearML is imported/connected only by a later explicit matrix execution."""
import json
from pathlib import Path


class ClearMLLog:
    def __init__(self,project):self.project=project;self.task=None

    def start(self,job,fingerprint):
        from clearml import Task
        if Task.is_offline():raise RuntimeError('Configure online ClearML before GPU execution')
        self.task=Task.init(project_name=self.project,task_name=job['id'],task_type=Task.TaskTypes.testing,
            reuse_last_task_id=False,auto_connect_arg_parser=False,auto_connect_frameworks=False,
            auto_resource_monitoring=False,auto_connect_streams=False,output_uri=False)
        self.task.set_parameters({'run/id':job['id'],'run/kind':job['kind'],'run/fingerprint':fingerprint,
                                  'run/argv':json.dumps(job['argv']),'run/timeout_s':job['timeout_s']})
        self.task.get_logger().report_text('Starting '+job['id'])

    def finish(self,job,record,log):
        if self.task is None:return
        try:
            record['clearml_task_id']=self.task.id
            self.task.upload_artifact('job_receipt',record,wait_on_upload=True)
            if log.is_file():self.task.upload_artifact('stdout',str(log),wait_on_upload=True)
            for i,path in enumerate(map(Path,job['outputs'])):
                # Never auto-upload caches, datasets, model weights or large dumps.
                if path.is_file() and path.stat().st_size<=5*1024**2:
                    self.task.upload_artifact(str(i)+'_'+path.name,str(path),wait_on_upload=True)
            self.task.get_logger().report_scalar('execution','wall_s',record['wall_s'],iteration=0)
            if record['status']!='done':self.task.mark_failed(status_reason=record.get('error','job failed')[:200])
        finally:self.task.close();self.task=None
