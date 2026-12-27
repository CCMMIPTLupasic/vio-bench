"""Cold extract and CPU rebuild all metric/figure inputs in a source archive."""
import argparse,pathlib,zipfile,hashlib,subprocess,sys,json,os
p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--out',required=True);p.add_argument('--receipt',required=True);a=p.parse_args();out=pathlib.Path(a.out).resolve();out.mkdir(exist_ok=False,parents=True)
with zipfile.ZipFile(a.archive) as z:
 assert z.testzip() is None
 manifest=json.loads(z.read('MANIFEST.json'))
 for name,item in manifest.items():
  assert not pathlib.PurePosixPath(name).is_absolute() and '..' not in pathlib.PurePosixPath(name).parts
  data=z.read(name);assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256']
 z.extractall(out)
env=dict(os.environ,MPLCONFIGDIR='/private/tmp/vio-repro-final-mpl',OPENBLAS_NUM_THREADS='2')
common=['--snapshot','snapshot','--reference-snapshot','reference-snapshot','--repo','code']
commands=[['evaluate.py',*common,'--out','rebuilt-evaluation'],['verify_evo.py',*common,'--evaluation','rebuilt-evaluation','--out','rebuilt-evo.json'],['scale_compatibility.py',*common,'--updates','study-source/original-causal-scale-updates.jsonl','--out','rebuilt-scale-compatibility'],['make_report.py',*common,'--evaluation','rebuilt-evaluation','--scale-compatibility','rebuilt-scale-compatibility','--out','rebuilt-report'],['error_diagnostic.py',*common,'--evaluation','rebuilt-evaluation','--out','rebuilt-error-diagnostic']]
for command in commands:
 with (out/('rebuild-'+command[0]+'.log')).open('w') as stream:subprocess.run([sys.executable,'study-source/'+command[0],*command[1:]],cwd=out,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=120)
checks={}
for folder in ['evaluation','scale-compatibility','error-diagnostic']:
 for path in (out/folder).rglob('*'):
  if not path.is_file() or path.suffix=='.pdf':continue
  relative=path.relative_to(out/folder);other=out/('rebuilt-'+folder)/relative
  checks[folder+'/'+str(relative)]=other.exists() and (json.loads(path.read_text())==json.loads(other.read_text()) if path.suffix=='.json' else path.read_bytes()==other.read_bytes())
for path in (out/'report').glob('*.png'):checks['report/'+path.name]=path.read_bytes()==(out/'rebuilt-report'/path.name).read_bytes()
assert checks and all(checks.values()),checks
receipt=dict(archive_sha256=hashlib.sha256(pathlib.Path(a.archive).read_bytes()).hexdigest(),manifest_entries_verified=len(manifest),all_JSON_TUM_and_PNG_equal=True,checked_files=len(checks),checks=checks,independent_evo=json.loads((out/'rebuilt-evo.json').read_text()),scope='CPU cold extraction only; does not launch estimator, GPU, install or network; PDFs may differ in creation metadata')
pathlib.Path(a.receipt).write_text(json.dumps(receipt,indent=2,allow_nan=False));print(json.dumps({k:v for k,v in receipt.items() if k not in ['checks','independent_evo']},indent=2))
