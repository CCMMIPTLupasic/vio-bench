from angular import *
from collections import defaultdict
data=defaultdict(list)
for r in csv.DictReader(open('axis.csv')):
    if r['ds']=='rosario' or r['case']=='clean':continue
    data[(r['ds'],r['case'],float(r['delta']))].append(r)
rows=[]
for r in csv.DictReader(open('stress.csv')):
    if r['ds']=='rosario' or r['method']!='turn' or r['case'] in ['clean','offset']:continue
    key=r['ds'],r['case'],float(r['delta'])
    values=data[key]
    k=np.array([float(v['gain']) for v in values])
    v=k*np.array([float(row['z'])>=2 for row in values])
    rows.append(dict(ds=key[0],case=key[1],delta=key[2],turn=int(r['active']),checked=np.count_nonzero(k),axes=np.count_nonzero(v[:-1]*v[1:]>0)))
save('counts.csv',rows)
for case in ['graph','gyro','both_visual']:
    for d in [.03,.05]:
        print(case,d,[sum(r[name]>0 for r in rows if r['case']==case and abs(r['delta'])==d) for name in ['turn','checked','axes']])
