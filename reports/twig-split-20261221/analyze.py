from split import *
def read(name):
    with open(name+'.csv') as h:return list(csv.DictReader(h))
def matrix(name='results'):
    return {(r['route'],r['model']):r for r in read(name)}
def col(d,m,k='pct'):
    return np.array([float(d[n,m][k]) for n in ROUTES])
if __name__=='__main__':
    d=matrix()
    for m in dict.fromkeys(k[1] for k in d):
        x=col(d,m)
        print(m,x.round(2),np.round((x.mean(),np.median(x)),3))
    for k in ['rho','ratio','count']:
        for c in ['KLT_R','KLT_T','gyro','acc']:
            print(k,c,np.round([float(r[k]) for r in read('repeatability') if r['channel']==c],2))
    print('p95', np.round(100*(col(d,'split','p95')/col(d,'strict','p95')-1),2))
    for n in ROUTES:print(n,*[round(float(d[n,m]['ape']),5) for m in ('strict','split','vision','imu')])
