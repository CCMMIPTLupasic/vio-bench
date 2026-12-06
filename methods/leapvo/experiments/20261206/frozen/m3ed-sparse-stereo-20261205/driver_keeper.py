"""Private matching NVIDIA userspace, bounded login lease; no system changes."""
import hashlib,json,os,shutil,subprocess,tarfile,time,urllib.request
from pathlib import Path
H=Path('/dev/shm/vio-sparse-stereo-andrey-20261205');H.mkdir(mode=0o700,exist_ok=True)
grant=json.loads((H/'grant.json').read_text());libs=H/'driver-libs';libs.mkdir(exist_ok=True)
url='https://developer.download.nvidia.com/compute/nvidia-driver/redist/nvidia_driver/linux-x86_64/nvidia_driver-linux-x86_64-580.178.04-archive.tar.xz'
digest='269bfbc57d176ea21eede622a5c638c84354ed70ffcc3d092679ce10d3fef409'
names=['libcuda.so.580.178.04','libnvidia-ml.so.580.178.04','libnvidia-gpucomp.so.580.178.04','libnvidia-nvvm.so.580.178.04','libnvidia-ptxjitcompiler.so.580.178.04']
archive=H/'download-created-by-this-keeper.tar.xz'
if not all((libs/n).exists() for n in names):
 assert not archive.exists(),'Preserve unexpected prior download'
 sha=hashlib.sha256()
 with urllib.request.urlopen(url,timeout=60) as response,archive.open('xb') as out:
  while chunk:=response.read(1024*1024):sha.update(chunk);out.write(chunk)
 assert sha.hexdigest()==digest
 with tarfile.open(archive,'r:xz') as tar:
  for member in tar:
   name=Path(member.name).name
   if name not in names or not member.isfile():continue
   stream=tar.extractfile(member);header=stream.read(5)
   if header!=b'\x7fELF\x02':continue
   with (libs/name).open('wb') as out:out.write(header);shutil.copyfileobj(stream,out)
 assert all((libs/n).exists() for n in names)
 # Only this newly created, hash-verified disposable download is removed.
 archive.unlink()
for name in names:
 for alias in (name.rsplit('.so.',1)[0]+'.so',name.rsplit('.so.',1)[0]+'.so.1'):
  p=libs/alias
  if not p.exists():p.symlink_to(name)
env=dict(LD_LIBRARY_PATH=str(libs)+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else ''),PYTHONDONTWRITEBYTECODE='1')
for key,folder in [('TMPDIR','tmp'),('CLEARML_CACHE_DIR','clearml-cache'),('CUDA_CACHE_PATH','cuda-cache'),('TORCH_HOME','torch-cache'),('HF_HOME','hf-cache'),('XDG_CACHE_HOME','cache'),('MPLCONFIGDIR','mpl')]:
 p=H/folder;p.mkdir(exist_ok=True);env[key]=str(p)
ready=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.used,memory.free,utilization.gpu','--format=csv,noheader'],env=dict(os.environ,**env),capture_output=True,text=True,check=True)
record=dict(environment=env,readiness=dict(source=url,sha256=digest,selected=names,output=ready.stdout,keeper_pid=os.getpid(),scope='Private ELF64 matched loadedkernel; disposable download removed; no globalsystem changes'),storage='private tmpfs; perjob ClearML and completionstreamtoMac')
(H/'driver-env.json').write_text(json.dumps(record,indent=2));print('DRIVER_READY',ready.stdout.strip(),flush=True)
while time.time()<grant['deadline_unix']+300 and not (H/'STOP_KEEPER').exists():time.sleep(10)
