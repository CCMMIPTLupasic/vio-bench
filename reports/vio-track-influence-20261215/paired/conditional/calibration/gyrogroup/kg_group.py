from pathlib import Path
import csv
root='results/track-influence-20261215/paired/conditional/calibration/gyrogroup'
d=Path(root)
rows=list(csv.DictReader((d/'comparison.csv').open()))
assert len(rows)==8 and len({r['task'] for r in rows})==8
p=Path('kg/nodes/exp/twig-gyrogroup-20261216.md')
s=p.read_text()
assert 'status: planned' in s
metrics={r['ds']+('_single_ape_m' if r['variant']=='singleOne' else '_blend_ape_m'):float(r['APE']) for r in rows}
mixed=[r for r in rows if r['variant']=='singleBlend']
metrics.update(base_winter_m=.840448,base_tree_m=2.086913,improved_count=sum(float(r['gain_mm'])>0 for r in mixed),max_gain_mm=max(float(r['gain_mm']) for r in mixed))
block='metrics:\n'+''.join(f'  {k}: {round(v,8)}\n' for k,v in metrics.items())+'raw:\n'
for k,f in [('summary','comparison.csv'),('report','twig-gyro-groups.pdf'),('sources','twig-gyro-groups-sources.zip')]:
 assert (d/f).is_file()
 block+="- {kind: "+k+", uri: 'proj://"+root+'/'+f+"'}\n"
s=s.replace('status: planned','status: done',1).replace('\n---\n','\n'+block+'---\n',1)
p.write_text(s.rstrip()+"""

Same six development routes as the original Balanced tests. Soft mixture of the PnP and gyro-conditioned visual membership weights based on profiled translation likelihoods with a Student-t rotation penalty. Same visual branch and metric step, no new calibration. The one-mode control changes only the gyro branch. APE on winter and Tree Tunnel slightly higher for the mixture. A single gyro translation improved Tree Tunnel APE by 18 mm with worse short-interval length errors. Results remain exploratory. Two initialization failures from different RevisionBuffer APIs resolved in n3 and n4. Local re-evaluation is authoritative due to ClearML metrics quota.
""")
