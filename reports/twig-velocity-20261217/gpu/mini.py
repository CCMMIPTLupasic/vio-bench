from pathlib import Path
import numpy as np
import csv,sys,zipfile,io
order='m3ed winter summer rosario park garden grass1 grass2 rough sand ponds city'.split()
z=zipfile.ZipFile(sys.argv[1])
ds=[n for n in order if 'shrink-'+n+'.csv' in z.namelist()]
print(ds)
for base in ('locked','middle-mild'):
 print(base)
 groups={}
 for n in ds:
    rows=list(csv.DictReader(io.TextIOWrapper(z.open('shrink-'+n+'.csv'))))
    for row in rows:
        if row['base']==base:groups.setdefault(row['model'],[]).append(float(row['ape']))
 for k,x in groups.items():
    gain=100*(1.-np.array(x)/groups['full'])
    print(k,'%.2f %.2f'%(gain[:6].mean(),gain[6:].mean()),np.round(gain,1))
