"""Extend the existing report delivery; original experiment receipts stay frozen."""
import hashlib,json,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-2h-20261205';remote='/home/bibaboba/projects/vio-bench'
receipt=json.loads((D/'mechanism-explanation-delivery.json').read_text())
for path,sha in receipt['SHA256'].items():assert hashlib.sha256((R/path).read_bytes()).hexdigest()==sha
sync=subprocess.run([str(Path.home()/'.local/bin/kg-sync'),'--project','vio-bench'],cwd=R,capture_output=True,text=True,check=True,timeout=90)
transport='ssh -o ProxyCommand=none -o ConnectTimeout=12'
for folder,names in [('results/baseline-suite-20261127',['report.html','topic-full.html','summary.json']),('results/depth-research-2h-20261205',['mechanism-evidence.json','mechanism-explanation-delivery.json']),('tools/depth_research_2h',['mechanisms.py','record_mechanisms.py','report.py','publish_mechanisms.py'])]:
 subprocess.run(['rsync','-a','-e',transport]+[str(R/folder/name) for name in names]+[f'bibaboba-vm:{remote}/{folder}/'],check=True,timeout=120)
result=subprocess.run(['ssh','-o','ProxyCommand=none','-o','ConnectTimeout=12','bibaboba-vm','sha256sum '+' '.join(remote+'/'+p for p in receipt['SHA256'])],capture_output=True,text=True,check=True,timeout=30)
actual={line.split()[1].removeprefix(remote+'/'):line.split()[0] for line in result.stdout.splitlines()};assert actual==receipt['SHA256']
registry=Path.home()/'.codex/exp-reports/registry.md';lines=registry.read_text().splitlines();hits=[i for i,line in enumerate(lines) if line.startswith('| vio-bench-online-baselines |')];assert len(hits)==1
if 'mechanism explanation added' not in lines[hits[0]]:lines[hits[0]]=lines[hits[0]].rstrip(' |')+'; mechanism explanation added: causal output-scale vs persistent neural birth-prior; raw-range/geometry cap clarified; no newruns. |'
registry.write_text('\n'.join(lines)+'\n')
receipt.update(delivered_unix=time.time(),bibaboba_verified=True,KG_sync=sync.stdout.strip(),previous_ClearML_card='Historical experimental report unchanged; this extension explains the implementation without a new experiment.')
(D/'mechanism-explanation-delivery.json').write_text(json.dumps(receipt,indent=2))
subprocess.run(['rsync','-a','-e',transport,str(D/'mechanism-explanation-delivery.json'),f'bibaboba-vm:{remote}/results/depth-research-2h-20261205/'],check=True,timeout=30)
print(json.dumps(receipt,ensure_ascii=False),flush=True)
