import json,tempfile,sys,unittest,subprocess,os,signal,time
from unittest.mock import patch
from pathlib import Path
from executor import execute_job


class ExecutorTests(unittest.TestCase):
    def test_resume_retries_failed_upload_without_rerunning_child(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();job=self.job(root,"from pathlib import Path\np=Path('result');p.mkdir();(p/'value.txt').write_text('once')\n")
            class Logger:
                def start(self,*args):pass
                def finish(self,*args):raise RuntimeError('upload failed')
            with self.assertRaises(RuntimeError):execute_job(job,root,resume=False,logger=Logger())
            class Recovered(Logger):
                def finish(self,*args):pass
            with patch('executor.subprocess.Popen',side_effect=AssertionError('must not rerun')):
                result=execute_job(job,root,resume=True,logger=Recovered())
            self.assertTrue(result['resumed']);self.assertNotIn('logging_error',result)

    def test_interruption_stops_real_child_and_records_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();job=self.job(root,'import time\ntime.sleep(10)\n');spawned=[]
            original=subprocess.Popen
            def spawn(*args,**kwargs):
                process=original(*args,**kwargs);wait=process.wait;spawned.append((process,wait));calls=[]
                def interrupted(timeout=None):
                    if not calls:calls.append(1);raise KeyboardInterrupt()
                    return wait(timeout=timeout)
                process.wait=interrupted;return process
            try:
                with patch('executor.subprocess.Popen',side_effect=spawn):
                    with self.assertRaises(KeyboardInterrupt):execute_job(job,root,resume=False)
                self.assertIsNotNone(spawned[0][0].poll())
                self.assertEqual(json.loads((root/'job-state/test.json').read_text())['status'],'failed')
            finally:
                for process,wait in spawned:
                    if process.poll() is None:process.kill();wait(timeout=2)

    def test_logging_failure_prevents_child_and_leaves_failed_state(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();job=self.job(root,"raise AssertionError('must not launch')\n")
            class BrokenLogger:
                def start(self,*args):raise RuntimeError('logging unavailable')
                def finish(self,*args):pass
            result=execute_job(job,root,resume=False,logger=BrokenLogger())
            self.assertEqual(result['status'],'failed');self.assertNotIn('returncode',result)
            self.assertEqual(json.loads((root/'job-state/test.json').read_text())['status'],'failed')

    def job(self,root,code,timeout=10):
        script=root/'worker.py';script.write_text(code)
        return dict(id='test',kind='test',argv=[sys.executable,str(script)],cwd=str(root),timeout_s=timeout,
                    inputs=[str(script)],outputs=[str(root/'result/value.txt')],work_dir=str(root/'result'),dependencies=[])

    def test_real_subprocess_resume_and_output_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();job=self.job(root,"from pathlib import Path\np=Path('result');p.mkdir();(p/'value.txt').write_text('ok')\n")
            result=execute_job(job,root,resume=False);self.assertEqual(result['status'],'done')
            second=execute_job(job,root,resume=True);self.assertTrue(second['resumed'])
            (root/'result/value.txt').write_text('tampered')
            with self.assertRaises(ValueError):execute_job(job,root,resume=True)

    def test_failed_attempt_is_preserved_and_can_be_retried(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();job=self.job(root,"from pathlib import Path\nimport sys\np=Path('result');p.mkdir();(p/'value.txt').write_text('partial')\ns=Path('attempted')\nif not s.exists():s.touch();sys.exit(1)\n(p/'value.txt').write_text('complete')\n")
            self.assertEqual(execute_job(job,root,resume=False)['status'],'failed')
            self.assertEqual(execute_job(job,root,resume=True)['status'],'done')
            self.assertEqual((root/'result/value.txt').read_text(),'complete')
            self.assertEqual(len(list((root/'failed-attempts').iterdir())),1)

    def test_timeout_marks_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();job=self.job(root,"import time\ntime.sleep(10)\n",timeout=.05)
            result=execute_job(job,root,resume=False)
            self.assertEqual(result['status'],'failed');self.assertTrue(result['timed_out'])


if __name__=='__main__':unittest.main()
