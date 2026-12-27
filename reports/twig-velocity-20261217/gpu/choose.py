import numpy as np,zipfile,csv,io,sys
z=zipfile.ZipFile(sys.argv[1])
order='m3ed winter summer rosario park garden grass1 grass2 rough sand ponds city'.split()
ds=[(n,j) for j in ('main','wide') for n in order[:6]]+[(n,'main') for n in order[6:]]
for model in ['locked','middle-mild']:
 rows={}
 for n,j in ds:
    for x in csv.DictReader(io.TextIOWrapper(z.open(f'linktest-{n}-{j}.csv'))):
        if x['parent']==model:rows.setdefault(x['model']+x['weight'],[]).append(float(x['ape']))
 base=rows['original0.0']
 gain={k:100.*(1.-np.array(v)/base) for k,v in rows.items()}
 def score(k):
    s=gain[k][:12]
    return np.mean(s)+np.minimum(0.,np.min(s)+1.)
 print(model,'top by six routes and worst case (100 and 121)')
 for k in list(sorted(gain,key=score,reverse=True))[:6]+['graph0.005','packet0.005']:
    a=gain[k];print(k,round(a[:12].mean(),2),round(a[:12].min(),2),round(a[12:].mean(),2),np.round(a[:6],1),np.round(a[12:],1))
