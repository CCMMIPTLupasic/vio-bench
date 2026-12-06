"""Download the same pinned neural prior once; readiness involves no GPU work."""
import hashlib,json,os,sys,urllib.request
from pathlib import Path
H=Path(__file__).resolve().parent
setup=json.loads((H/'frozen_terra_neural_setup.json').read_text());expected=setup['neural_birth_completion']['checkpoint_sha256']
weights=H/'depth-models/unidepth-vits';weights.mkdir(parents=True,exist_ok=True)
target=weights/'model.safetensors';url='https://huggingface.co/lpiccinelli/unidepth-v2-vits14/resolve/038c238f06c87b6c2f5b3749fd51fbf442b1f218/model.safetensors'
if not target.exists():
 partial=weights/'created-by-prepare-neural.part';assert not partial.exists(),'Preserve unexpected partial'
 with urllib.request.urlopen(url,timeout=60) as response,partial.open('xb') as out:
  while chunk:=response.read(1024*1024):out.write(chunk)
 assert hashlib.sha256(partial.read_bytes()).hexdigest()==expected;partial.rename(target)
assert hashlib.sha256(target.read_bytes()).hexdigest()==expected
p=H/'unidepth-src/unidepth/utils/visualization.py';text=p.read_text()
if 'import wandb\n' in text and '    import wandb\n' not in text:
 text=text.replace('import wandb\n','');needle='def log_train_artifacts(rgbs, gts, preds, ds_name, step, infos={}):\n';assert text.count(needle)==1;text=text.replace(needle,needle+'    import wandb\n');p.write_text(text)
os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(H/'unidepth-src'))
from unidepth.models import UniDepthV2
ready=dict(checkpoint_sha256=expected,bytes=target.stat().st_size,source_commit='8d8cfe4c7ee15297099983607febf0d4f32eb3d6',CPU_import_ok=True,GPU_inference_started=False,adaptation='Only lazy wandb training import; V2 model math unchanged')
(H/'NN_READY.json').write_text(json.dumps(ready,indent=2));print('NEURAL_READY',json.dumps(ready),flush=True)
