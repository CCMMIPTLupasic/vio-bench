from playback import *
import csv
rows=list(csv.DictReader(open('stress.csv')))
result=[]
for group in ('M3ED','other','all'):
    data=[r for r in rows if group=='all' or (r['route'] in list(cams)[:4])==(group=='M3ED')]
    # Use identical segments where the original error is small. This keeps both signs represented.
    base={(r['route'],r['end']) for r in data if float(r['fac'])==1 and abs(float(r['goal']))<.05}
    for model in ('b','shrunk','avg','ratio'):
        for fac in (.9,1.1):
            pairs=[(float(r['goal']),float(r[model])) for r in data if float(r['fac'])==fac and (r['route'],r['end']) in base]
            y,x=np.array(pairs).T
            if model!='b':x=np.expm1(x)
            result.append(dict(group=group,model=model,fac=fac,n=len(x),correct=int(sum(y*x>0)),correct_strong=int(sum((y*x>0)&(abs(x)>.005))),med_needed=100*np.median(y),med_response=100*np.median(x),median_abs_pp=100*np.median(abs(y-x))))
            print(group,model,fac,len(x),sum(y*x>0),sum((y*x>0)&(abs(x)>.005)),np.round([100*np.median(y),100*np.median(x),100*np.median(abs(y-x))],2))
save('stress-summary.csv',result)
