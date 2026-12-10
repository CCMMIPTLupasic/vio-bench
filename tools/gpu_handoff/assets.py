"""Pinned public source/checkpoint assets. No model import or GPU operations."""
import argparse,hashlib,json,shlex,subprocess
from pathlib import Path

MODELS={
 'SceneTracker':dict(repo='https://github.com/wwsource/SceneTracker.git',commit='826a1decc38eeeb417cae48c090fc3c7652d7a43',subtree='model',
     weight='scenetracker-odyssey-200k.pth',sha256='7dad8d8647b89daee835d81dc59b13331ded0729127f423875ca6ace06673351',
     url='https://huggingface.co/wwcreator/SceneTracker/resolve/a55625022f202760aba691e1826f953f8ea0da18/scenetracker-odyssey-200k.pth'),
 'DELTA':dict(repo='https://github.com/snap-research/DELTA_densetrack3d.git',commit='3367cda1c74d19e73296165f9826b213211678dd',subtree='densetrack3d/models',
     weight='densetrack3d.pth',sha256='7da306765904ec0b02e9cc8a33406250818680a1ad0b63384ae73cd58d4ef6cc',
     drive_id='18d5M3nl3AxbG4ZkT7wssvMXZXbmXrnjz')}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def verify_source(source,model):
    head=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    changed=subprocess.check_output(['git','-C',str(source),'diff','--name-only','HEAD','--',model['subtree']],text=True).strip()
    if head!=model['commit'] or changed:raise ValueError('Unexpected asset source: '+str(source))
    return head


def verify(root):
    root=Path(root);result={}
    for name,m in MODELS.items():
        source=root/name
        head=verify_source(source,m)
        digest=sha(root/'checkpoints'/m['weight'])
        if digest!=m['sha256']:raise ValueError('Checkpoint checksum mismatch: '+name)
        result[name]=dict(commit=head,checkpoint_sha256=digest)
    return result


def install(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);weights=root/'checkpoints';weights.mkdir(exist_ok=True)
    for name,m in MODELS.items():
        source=root/name
        if not source.exists():
            subprocess.run(['git','clone','--filter=blob:none','--no-checkout',m['repo'],str(source)],check=True)
            subprocess.run(['git','-C',str(source),'sparse-checkout','set',m['subtree']],check=True)
            subprocess.run(['git','-C',str(source),'checkout','--detach',m['commit']],check=True)
        verify_source(source,m)
        target=weights/m['weight']
        if target.exists():
            if sha(target)!=m['sha256']:raise ValueError('Existing checkpoint differs; keep it and choose a new asset root')
            continue
        part=target.with_suffix('.part')
        if 'url' in m:subprocess.run(['curl','-fL','--retry','3','--continue-at','-',m['url'],'-o',str(part)],check=True)
        else:
            import gdown
            if not gdown.download(id=m['drive_id'],output=str(part),resume=True):raise RuntimeError('DELTA download failed')
        if sha(part)!=m['sha256']:raise ValueError('Downloaded checkpoint checksum mismatch: '+name)
        part.replace(target)
    result=verify(root);(root/'assets.lock.json').write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',required=True)
    ap.add_argument('--execute',action='store_true');ap.add_argument('--verify',action='store_true');a=ap.parse_args()
    if a.verify:print(json.dumps(verify(a.root),indent=2))
    elif a.execute:print(json.dumps(install(a.root),indent=2))
    else:print(json.dumps(dict(asset_root=a.root,execution_requested=False,models=MODELS),indent=2))
