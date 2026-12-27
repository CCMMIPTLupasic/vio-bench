from run import *
def calibrate():
    rows=list(csv.DictReader(open('out.csv')))
    ratios={}
    for n in names:
        pair=[sum(float(r['mean_shift'])for r in rows if r['route']!=n and r['method']==m) for m in ['split','drift']]
        ratios[n]=pair[0]/pair[1]
    save('ratios',[dict(route=n,ratio=x)for n,x in ratios.items()])
if __name__=='__main__':calibrate()
