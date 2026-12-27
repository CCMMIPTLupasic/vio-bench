from pathlib import Path
import csv,shutil
g=Path('../gpu')
r=list(csv.DictReader(open(g/'gpu.csv')))
routes='m3ed winter summer rosario park garden grass1 grass2 rough sand ponds city'.split()
labels=['Tree Tunnel','FoMo · зима','FoMo · лето','Rosario 03','ROVER Park','ROVER Garden','Grass01','Grass02','Rough Road','Sand','Ponds','UCity']
rows=[]
for ds,label in zip(routes,labels):
    def get(m):return next(a for a in r if (a['ds'],a['profile'],a['mode'])==(ds,m,'max'))
    a=get('turn-check');b=get('observer')
    rows.append(dict(name=label,before_m=a['ape'],observer_m=b['ape'],reduction_pct=100*(1-float(b['ape'])/float(a['ape'])),**{k:b[k] for k in ['input_hz','fps','frames','poses','paired','peak_mib','reserved_mib','task']}))
with open('results.csv','w') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
shutil.copy(g/'latency.csv','latency.csv')
