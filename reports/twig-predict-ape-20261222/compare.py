from overview import *
def show(file):
    r=data(file);b=data('diagnosis')
    age=column(b,'age');full=column(b,'age','frames')==84
    cars=np.array([not v['route'].startswith('spot')for v in b if v['method']=='age'])
    k=list(dict.fromkeys(t['method'] for t in r))
    print('age',k)
    x=np.stack([age]+[column(r,t) for t in k],axis=1)
    for t,v in zip([v for v in b if v['method']=='age'],x):print(t['split'],t['route'],t['frames'],*(round(u,4)for u in v))
    for base in [0,1]:
        gain=(1-x/x[:,base,None])*100
        for q in (cars,full&cars,~cars,full):
            print(base,q.sum(),(gain[q]>0).sum(axis=0),np.median(gain[q],axis=0).round(2))
    print('not converged',[(v['route'],v['method'],v['step'])for v in r if float(v['step'])>=1.e-5])
if __name__=='__main__':show(sys.argv[1]if len(sys.argv)>1 else 'uncertain')
