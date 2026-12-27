from experiment import *
def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
def matrix(name='results'):
    return {(r['route'],r['model']):r for r in read(name)}
def col(d,m,k='pct'):
    return np.array([float(d[n,m][k]) for n in ROUTES])
if __name__=='__main__':
    for name in sys.argv[1:] or ['results']:
        d=matrix(name)
        for tag in dict.fromkeys(k[1] for k in d):
            print(tag,col(d,tag,'ape').round(3),col(d,tag).round(2),col(d,tag).mean().round(3))
