"""Aggregate dependent repeats within a sequence before reporting across sequences."""
from pathlib import Path
import numpy as np
import csv
def read(f):
    with open(f) as stream:return list(csv.DictReader(stream))
def save(f,rows):
    with open(f,'w')as stream:
        writer=csv.DictWriter(stream,rows[0]);writer.writeheader();writer.writerows(rows)
MAIN=['m3ed','ponds','sand','city','summer','winter','rosario']
FRESH=MAIN[:4]+['spot_easy','spot_hard']
HELD=['easy2','sand2','road1','plaza']
def change(y,x):return 100*(np.asarray(y)/np.asarray(x)-1)
def geo(z):return 100*np.expm1(np.mean(np.log1p(np.asarray(z)/100)))
def starts():
    p=read('origins.csv')+read('online_starts.csv')
    rows=[];detail=[]
    for n in FRESH:
        d=read(f'sensitivity/{n}-0000.csv')[2]
        o=[d]+[r for r in p if r['route']==n]
        a={tag:sorted([x for x in o if x['model']==tag],key=lambda x:float(x['start']))for tag in ('base','image','online')}
        assert all(len(k)==25 for k in a.values())
        for i in range(25):
            assert all(float(k[i]['start'])==i/32 and int(k[i]['paired'])==int(a['base'][i]['paired'])for k in a.values())
        x,y,z=[np.array([float(r['ape'])for r in a[k]])for k in ('base','image','online')]
        u=change(z,x);v=change(y,x)
        for i in range(25):detail.append(dict(route=n,start=i/32,base=x[i],fixed=y[i],online=z[i],fixed_pct=v[i],online_pct=u[i],paired=a['base'][i]['paired']))
        rows.append(dict(route=n,base=x[0],fixed=y[0],online=z[0],pct=u[0],wins=(u[1:]<0).sum(),median=np.median(u[1:]),geomean=geo(u[1:]),q25=np.percentile(u[1:],25),q75=np.percentile(u[1:],75),min=u[1:].min(),max=u[1:].max(),vs_fixed=geo(change(z[1:],y[1:]))))
    save('fresh_summary.csv',rows);save('fresh_starts.csv',detail)
    print('KLT full, restarts',geo([r['pct']for r in rows]),geo([r['geomean']for r in rows]))
    print([(r['route'],r['wins'].item(),round(float(r['median']),1))for r in rows])
def stress():
    rows=[];j=0;allrows=[]
    while all(Path(f'sensitivity/{n}-{j:04d}.csv').exists()for n in FRESH):
        for n in FRESH:
            d=read(f'sensitivity/{n}-{j:04d}.csv')
            assert len(d)==3 and d[0]['model']=='raw'and d[1]['model']=='prior' and d[2]['model']=='online'
            assert len({int(x['paired'])for x in d})==1 and len({int(x['poses'])for x in d})==1
            base,fixed,online=[float(x['ape'])for x in d]
            if j:allrows+=d
            rows.append(dict(route=n,draw=j,scenario=d[0]['scenario'],seed=d[0]['seed'],skew_ms=float(d[0]['skew_ms']),clock_ms=float(d[2]['clock_ms']),base=base,fixed=fixed,online=online,pct=change(online,base),prior_pct=change(fixed,base),vs_prior=change(online,fixed)))
        j+=1
    count=(j-1)//12*12
    print('Complete draws',j-1,'used',count)
    if count<12:return
    save('stress_all.csv',allrows)
    save('stress_matched.csv',rows)
    selected=[r for r in rows if 0<r['draw']<=count]
    out=[]
    for mode in ('clock','constant','turn','drift','white','mixed','overall'):
        for n in FRESH+['all']:
            v=[r for r in selected if (n=='all'or r['route']==n)and (mode=='overall'or r['scenario']==mode)]
            err=[r['clock_ms']-rows[FRESH.index(r['route'])]['clock_ms']-r['skew_ms']for r in v]
            x=np.array([r['pct']for r in v]);y=[r['prior_pct']for r in v];p=[r['vs_prior']for r in v]
            out.append(dict(route=n,scenario=mode,count=len(x),max_draw=count,geo=geo(x),median=np.median(x),prior_geo=geo(y),vs_prior=geo(p),p10=np.percentile(x,10),p90=np.percentile(x,90),wins=np.sum(x<0),delay_rmse=np.mean(np.square(err))**.5,delay_mae=np.mean(np.abs(err))))
    save('stress_summary.csv',out)
def main():
    rows=[]
    for stage,file in [('joint','first.csv'),('clock','timed.csv'),('angular','temporal_ape.csv'),('partial','retimed.csv'),('step','step_ape.csv')]:
        if not Path(file).exists():continue
        d=read(file)
        for tag in dict.fromkeys(r['model']for r in d):
            if tag in ('dense','zero'):continue
            for n in MAIN+['all']:
                v=[r for r in d if r['model']==tag and (n=='all'or r['route']==n)]
                y=[r for r in v if float(r.get('origin',0))==0]
                x=[float(r['pct'])for r in y]
                z=[float(r['pct'])for r in v if float(r.get('origin',0))>0]
                if stage=='angular' and Path('temporal_starts.csv').exists():
                    z=[float(r['pct'])for r in read('temporal_starts.csv') if r['model']==tag and (n=='all'or r['route']==n)and float(r['origin'])>0]
                rows.append(dict(stage=stage,route=n,model=tag,count=len(y),ape=np.mean([float(r['ape'])for r in y])if n!='all'else '',geo=geo(x),origins=len(z),geo_restart=geo(z)if z else '',med_restart=np.median(z)if z else '',wins_restart=sum(k<0 for k in z)if z else ''))
    save('main_summary.csv',rows)
if __name__=='__main__':
    main()
    if Path('origins.csv').exists():starts()
    stress()
