"""Mirror completed report artifacts with known-host verification and SHA readback."""
import hashlib,json,time
from pathlib import Path
import paramiko
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/m3ed-root-cause-20261206'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 remote='/home/bibaboba/projects/vio-bench';client=paramiko.SSHClient();client.load_host_keys('/Users/higz/.ssh/known_hosts');client.set_missing_host_key_policy(paramiko.RejectPolicy());client.connect('10.254.78.30',username='bibaboba',key_filename='/Users/higz/.ssh/id_ed25519',timeout=10,auth_timeout=10,allow_agent=True,look_for_keys=False);s=client.open_sftp()
 def mkdir(path):
  try:s.stat(path)
  except FileNotFoundError:mkdir(str(Path(path).parent));s.mkdir(path)
 files=[p for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('.')]
 files += [p for p in (ROOT/'tools/m3ed_root_cause').iterdir() if p.is_file()]
 report=ROOT/'results/baseline-suite-20261127';files += [report/p for p in ('report.html','topic-full.html','summary.json','vio-results-by-dataset-20261128.pdf','pdf-receipt.json')]
 files += [ROOT/'tools/baseline_suite'/p for p in ('finish.py','pdf_report.py')]
 expected={};video=OUT/'ride-h264.mp4'
 for src in files:
  rel=str(src.relative_to(ROOT));dst=remote+'/'+rel;mkdir(str(Path(dst).parent))
  # The preview already transferred this identical video. Still hash it below.
  skip=False
  if src==video:
   try:skip=s.stat(dst).st_size==src.stat().st_size
   except FileNotFoundError:pass
  if not skip:s.put(str(src),dst)
  if src in (report/'report.html',report/'topic-full.html',report/'vio-results-by-dataset-20261128.pdf',OUT/'results.tar.gz',OUT/'analysis.json',video):expected[dst]=sha(src)
 code='import hashlib,json;from pathlib import Path;paths='+repr(list(expected))+';print(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}))'
 i,o,e=client.exec_command('python3 -',timeout=30);i.write(code);i.channel.shutdown_write();actual=json.loads(o.read().decode());errors=e.read().decode();assert o.channel.recv_exit_status()==0,errors;assert actual==expected
 result=dict(status='verified',checked_unix=time.time(),SHA256=expected,files=len(files));(OUT/'bibaboba-receipt.json').write_text(json.dumps(result,indent=2));s.put(str(OUT/'bibaboba-receipt.json'),remote+'/results/m3ed-root-cause-20261206/bibaboba-receipt.json');s.close();client.close();print(json.dumps(dict(status='verified',files=len(files),hashes=len(expected))),flush=True)

if __name__=='__main__':main()
