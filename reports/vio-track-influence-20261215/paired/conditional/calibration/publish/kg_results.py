"""Insert verified numbers into planned research records on the project VM."""
import csv,math
from pathlib import Path
root='results/track-influence-20261215/paired/conditional/calibration'
d=Path(root)
def load(k):return list(csv.DictReader((d/(k+'.csv')).open()))
def read(k,**filters):return next(r for r in load(k) if all(r[x]==str(y) for x,y in filters.items()))
records=load('validated')
assert len(records)==239
r={(x['ds'],x['variant'][6:]):x for x in records}
def v(ds,variant,field='APE'):return float(r[ds,variant][field])
def raw(key,filename):
 assert (d/filename).is_file()
 return '- {kind: '+key+", uri: 'proj://"+root+'/'+filename+"'}\n"
links=raw('runs','validated.csv')+raw('report','twig-calibration.pdf')+raw('source','twig-calibration-sources.zip')
todo={}
def plan(name,numbers,summary,detail):
 p=Path('kg/nodes/exp/twig-calibration-'+name+'-20261216.md')
 s=p.read_text()
 assert 'status: planned' in s
 block='metrics:\n'+''.join(f'  {k.lower()}: {round(val,7)}\n' for k,val in numbers.items())+'raw:\n'+links+raw('detail',detail+'.csv')
 todo[p]=s.replace('status: planned','status: done',1).replace('\n---\n','\n'+block+'---\n',1).rstrip()+'\n\n'+summary+'\n'
st=['m3ed','sand','ponds'];rgb=['grass2','grass1','rough'];allst=st+['city']
def values(ds,modes):return {k+'_'+m+'_m':v(k,m) for k in ds for m in modes}
plan('bias',values(st,['Joint10','FixedZero','SumZero','BA','Packet']),'Direct Schur offset estimates were unstable. Four early technical failures in c1 and c8–10 corrected in subsequent launches. Local audit covers all 239 successful calibration runs. ClearML metric quota reached.','lidar_stats')
plan('metric',values(allst,['MetricFixed','MetricSix']),'Step correction chosen before urban results. Three of four wins over +1.5px in the same step. Tree Tunnel favors its fixed correction. Multiple variants examined on the three forest routes.','depth_comparison')
plan('teso',values(st,['TESO','MetricSix']),'Our horizontal triangulation using the reference TESO optimizer and SIFT, exact top five descriptors. Measured separately, median overhead 107–109 ms CPU per pair. This comparison concerns the integration in TWIG.','depth_comparison')
plan('rgbd',values(rgb,['Raw','Adaptive','Quadratic','Z','Inv']),'Inverse Z adjustment helps two of three, adding metres hurts all. Temporal uncertainty coverage closer to nominal on Grass01 and Rough without reliable APE gain. No retraining on held-out routes.','depth_uncertainty')
plan('stress',values(st,['AutoJump','FixedJump','AutoWave','FixedWave','AutoVertical','FixedVertical','AutoScale','FixedScale']),'Controlled image shifts, virtual rotations and scale changes. Matched clean estimates track jumps with 6–16 s delay. No general self-calibration demonstrated.','response')
plan('feedback',values(allst,['MetricN1','FeedN1','MetricSix','FeedSix']),'Negative input shift loses metric support. Feeding the older estimate into the mask can recover points but also changes BA initialization. Time order of the feedback verified.','response')
plan('tilt',values(allst,['MetricSix','Field']),'Exploratory after all routes inspected. Spatial slope improved lidar errors in a separate causal test on stored KLT tracks. Trajectory control evaluated separately with full packets.','tilt')
assert len(todo)==7
for p,s in todo.items():p.write_text(s)
