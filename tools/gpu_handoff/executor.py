"""Sequential subprocess execution and provenance; no neural library import."""
import hashlib,json,os,signal,subprocess,time,shutil
from pathlib import Path


def digest(path):
    path=Path(path);h=hashlib.sha256()
    if path.is_file():
        with path.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    elif path.is_dir():
        files=sorted(p for p in path.rglob('*') if p.is_file() and not any(x in ('.git','__pycache__','.pytest_cache') for x in p.relative_to(path).parts))
        for p in files:h.update(str(p.relative_to(path)).encode());h.update(digest(p).encode())
        if (path/'.git').exists():h.update(subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD']))
    else:raise ValueError('Missing input/artifact: '+str(path))
    return h.hexdigest()


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def terminate(process):
    if process is not None:
        try:os.killpg(process.pid,signal.SIGTERM)
        except ProcessLookupError:return
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:pass
        # A group leader may exit while its descendants ignore SIGTERM.
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        process.wait()


def execute_job(job,root,*,resume,logger=None):
    root=Path(root).resolve();state=root/'job-state'/(job['id']+'.json')
    hashes={p:digest(p) for p in job['inputs']}
    fingerprint=hashlib.sha256(json.dumps(dict(job=job,inputs=hashes),sort_keys=True).encode()).hexdigest()
    previous=json.loads(state.read_text()) if state.exists() else None
    if previous:
        if not resume:raise ValueError('Job state exists; use --resume or a new output root: '+job['id'])
        if previous['status']=='done':
            actual={p:digest(p) for p in job['outputs']}
            if previous['fingerprint']!=fingerprint or actual!=previous['output_sha256']:
                raise ValueError('Resume fingerprint/artifact mismatch: '+job['id'])
            if previous.get('logging_error'):
                if logger is None:raise ValueError('Resume needs a logger to retry the failed upload')
                recovered=dict(previous);recovered.pop('logging_error')
                try:
                    logger.start(job,fingerprint)
                    logger.finish(job,recovered,Path(previous['log']))
                except Exception as error:
                    previous['logging_error']=str(error);atomic_json(state,previous)
                    raise RuntimeError('Logging retry failed; outputs retained: '+job['id']) from error
                previous=recovered;atomic_json(state,previous)
            return dict(previous,resumed=True)
        if previous['status']=='running':raise ValueError('Interrupted job needs inspection; do not run it twice: '+job['id'])
        if previous['status']=='failed':
            archive=root/'failed-attempts'/(job['id']+'-'+str(time.time_ns()));archive.mkdir(parents=True)
            atomic_json(archive/'job.json',previous)
            if Path(previous['log']).is_file():shutil.copyfile(previous['log'],archive/'stdout.log')
            owned=Path(job['work_dir']).resolve() if job.get('work_dir') else None
            if owned and owned.exists():
                if root not in owned.parents:raise ValueError('Refusing to move work outside output root')
                owned.replace(archive/'outputs')
            else:
                for p in map(Path,job['outputs']):
                    if p.exists():raise ValueError('Failed unowned output needs inspection: '+str(p))
    elif any(Path(p).exists() for p in job['outputs']):raise ValueError('Refusing untracked existing output: '+job['id'])
    log=root/'logs'/(job['id']+'.log');log.parent.mkdir(parents=True,exist_ok=True)
    record=dict(schema=1,id=job['id'],kind=job['kind'],status='running',fingerprint=fingerprint,input_sha256=hashes,
                argv=job['argv'],cwd=job['cwd'],started_unix=time.time(),log=str(log),timed_out=False)
    atomic_json(state,record)
    t=time.monotonic();process=None;interrupted=None
    try:
        if logger:logger.start(job,fingerprint)
        with log.open('w') as stream:
            process=subprocess.Popen(job['argv'],cwd=job['cwd'],stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            record['pid']=process.pid;atomic_json(state,record)
            try:code=process.wait(timeout=job['timeout_s'])
            except subprocess.TimeoutExpired:
                record['timed_out']=True;terminate(process);code=process.returncode
        record['returncode']=code
        if code!=0:raise RuntimeError('Child exit '+str(code)+(' (timeout)' if record['timed_out'] else ''))
        if any(not Path(p).exists() or (Path(p).is_file() and Path(p).stat().st_size==0) for p in job['outputs']):
            raise RuntimeError('Child returned success without required artifacts')
        if job['kind']=='raw':
            child=json.loads(Path(job['outputs'][0]).read_text())
            if child.get('status')!='inference_passed':raise RuntimeError('Raw tracker did not complete inference')
        if job.get('role')=='capture':
            import numpy as np
            cache=Path(job['outputs'][3]);meta=json.loads((cache/'manifest.json').read_text())
            files=list(cache.glob('frame_*.npz'))
            if meta.get('track_confidence',{}).get('schema')!=1 or not files:raise RuntimeError('Capture lacks confidence-bearing track cache')
            for path in files:
                with np.load(path,allow_pickle=False) as z:
                    if 'confidence' not in z or z['confidence'].shape!=z['visibility'].shape:raise RuntimeError('Incomplete confidence cache: '+str(path))
        record.update(status='done',output_sha256={p:digest(p) for p in job['outputs']})
    except BaseException as error:
        terminate(process);record.update(status='failed',error=type(error).__name__+': '+str(error))
        if not isinstance(error,Exception):interrupted=error
    record['wall_s']=time.monotonic()-t;atomic_json(state,record)
    if logger:
        try:logger.finish(job,record,log)
        except Exception as error:
            record['logging_error']=str(error);atomic_json(state,record)
            raise RuntimeError('Logging failed; job outputs retained: '+job['id']) from error
        atomic_json(state,record)
    if interrupted:raise interrupted
    return record
