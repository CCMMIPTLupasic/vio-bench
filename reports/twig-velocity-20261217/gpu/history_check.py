"""Re-align the very same intervals of full streams. No estimator resets here."""
from contrast import *
from restart import starts,crop
def evaluate_all(n,v):
    a=observe(raw(n,v));a.update(ds=n,variant=v)
    y=next(y for key,y in candidates(a) if key=='middle-mild')
    p0=a['p'];p1=publish(a,complete(a,y))
    assert np.array_equal(p0[:,0],p1[:,0])
    x=delta(a,p0)[1];z=delta(a,p1)[1]
    result=[]
    for duration in [45,90]:
        for k in starts(a,duration,5.):
            b,_=crop(a,k,duration)
            t=b['head'][:,0]
            I=p0[:,0].searchsorted(t)
            assert np.array_equal(p0[I,0],t)
            old=rms(delta(a,p0[I])[1]);new=rms(delta(a,p1[I])[1])
            row=dict(ds=n,variant=v,seconds=duration,rep=k,t=t[0]-p0[0,0],turn=old,observer=new,gain=100*(1-new/old))
            for mode in ['cold','warm']:
                q=read('observer-start/'+f'{mode}-{duration}-{n}-{v}-{k}.csv')
                data={r['model']:float(r['ape']) for r in q}
                row[mode]=data['middle-mild']
                row[mode+'_gain']=100*(1-data['middle-mild']/data['current'])
            result.append(row)
    lengths=[]
    for h in [1,2,5,10,20,30,45,60,90,120,180,240,300]:
        t=delta(a,p0)[0]
        j=t.searchsorted(t+h)
        i=np.flatnonzero(j<len(t))
        if len(i)<10:continue
        i=i[t[j[i]]-t[i]<h+.35]
        if len(i)<10:continue
        j=j[i]
        e0=rms(x[j]-x[i]);e1=rms(z[j]-z[i])
        lengths.append(dict(ds=n,variant=v,span=h,samples=len(i),turn=e0,observer=e1,gain=100*(1-e1/e0)))
    return result,lengths
if __name__=='__main__':
    cv2.setNumThreads(1)
    data=[];spans=[]
    for n in routes:
        for v in ['main','wide']:
            r,h=evaluate_all(n,v)
            data+=r;spans+=h
            write('intervals.csv',data);write('spans.csv',spans)
    for sec in (45,90):
        a=[x for x in data if x['seconds']==sec]
        print(sec,len(a),{k:round(float(np.mean([x[k] for x in a])),3) for k in ('gain','cold_gain','warm_gain')})
    for sec in (1,5,10,30,45,90):
        a=[x for x in spans if x['span']==sec]
        print('span',sec,[(x['ds'],round(float(x['gain']),2)) for x in a if x['variant']=='main'])
