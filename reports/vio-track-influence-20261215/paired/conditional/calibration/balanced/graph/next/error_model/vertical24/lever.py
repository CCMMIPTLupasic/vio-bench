"""When correcting a tilt, preserve the rotated displacement of the camera centre."""
from robust import *
def anchor_rotate(y,d,arm,scale=1.):
    camera=y.copy()
    camera[:,1:4]+=R.from_quat(y[:,4:]).apply(arm)
    out=rotate(camera,d,scale)
    out[:,1:4]-=R.from_quat(out[:,4:]).apply(arm)
    return out
def armshift(y,z,arm,scale=1.):
    d=(R.from_quat(z[:,4:])*R.from_quat(y[:,4:]).inv()).as_rotvec()
    a=anchor_rotate(y,d,arm,scale);b=rotate(y,d,scale)
    copy=z.copy();copy[:,1:4]+=a[:,1:4]-b[:,1:4]
    return copy
def adjust(a,arm=False,full=False,vertical=Vertical()):
    y=a['post'].copy()
    if arm and full:y=armshift(a['pre'],y,a['T'][:3,3])
    z=prep(dict(a,post=y))
    d=vertical.delta(z)
    if not arm:return rotate(y,d)
    return anchor_rotate(y,d,a['T'][:3,3])
def test(a):
    rows=[evaluate(a,a['y'],'current')]
    for mode in ('imu','camera','both'):
        y=adjust(a,mode!='imu',mode=='both')
        rows.append(evaluate(a,y,mode+'-tilt'))
        o=observations(a,y)
        h,_=history(a,o,Options(unc=2.),nlag=4)
        for tag,z in [('full',revise(y,h,0)),('mean',aggregate(y,h,4))]:
            rows.append(evaluate(a,z,mode+'-'+tag))
            q=armshift(y,z,a['T'][:3,3])
            rows.append(evaluate(a,q,mode+'-'+tag+'-arm'))
            r=armshift(y,z,a['T'][:3,3],np.repeat(1.+np.clip(h[:,0,3],-.1,.1),2))
            if tag=='full':rows.append(evaluate(a,r,mode+'-'+tag+'-length'))
    return rows
if __name__=='__main__':
    rows=[]
    for v in ['main','wide','recentB','wideB','recentA']:
        for n in routes:
            rows.extend(test(load(n,v)))
            write('lever.csv',rows)
            print(v,n,flush=True)
