from summary import *
def rows(f):
    with open(f+'.csv') as h:return list(csv.DictReader(h))
d=data();d.update(data('controls.csv'))
def attr(mode,key='ape'):
    return np.array([d[n,mode][key] for n in ROUTES])
def segment(n,m):
    return np.array([float(r['ape']) for r in rows('segments') if r['route']==n and r['model']==m])
def shifts(n):
    return np.array([float(r['ape']) for r in rows('shifts') if r['route']==n and int(r['offset'])>0])
if __name__=='__main__':
    out=[]
    for n in ROUTES:
        s=segment(n,'strict')
        x=segment(n,'rv')
        r=np.load('paths/'+n+'-rv.npz')['records']
        p=shifts(n)
        row=dict(route=n,base=d[n,'strict']['ape'],joint=d[n,'rv']['ape'],pct=d[n,'rv']['pct'],p95base=d[n,'strict']['p95'],p95joint=d[n,'rv']['p95'],
             base20=np.median(s),joint20=np.median(x),segments=len(x),won20=int((x<s).sum()),shift_median=np.median(p),won_shifts=int((d[n,'rv']['ape']<p).sum()),
             fraction_v_floor=np.mean(r[:,4]<-np.log(4)+1.e-6),std_R=np.median(np.exp(r[:,3]/2)),std_V=np.median(np.exp(r[:,4]/2)),
             matched=d[n,'matched']['ape'],forecast_gain=(d[n,'fixed']['pred']-d[n,'rv']['pred'])/d[n,'rv']['components'])
        out.append(row)
        print(n,len(x),sum(x<s),np.round((x/s-1)*100,2),row['won_shifts'])
    save('comparison.csv',out)
    print(sum(a['won20'] for a in out),sum(a['segments'] for a in out))
    for mode in DEFAULT+['matched','other','relative','inflate','shortEM','longEM']:
        print(mode,np.round([attr(mode,'pct').mean(),np.median(attr(mode,'pct')),np.median(attr(mode,'ms'))],5))
