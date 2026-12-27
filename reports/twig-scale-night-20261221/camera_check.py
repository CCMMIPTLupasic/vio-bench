from local_eval import *
from memory import keep
from camera_trials import scenarios
def check():
    rows=[]
    for n in ('sand','ponds','city','long','penno'):
        D,_=read(n)
        for scenario in scenarios:
            z=np.load('camera/'+n+'-'+scenario+'.npz')
            t=z['t']
            mods={'base':z['base'],'old':z['old'],'paired':z['paired']}
            for key,tag in [('guard','base'),('retain','retain0.05')]:
                u,w=(keep(t,z[k],tag,None) for k in ('all','pixel6'))
                mods[key]=np.where(u*w>0,np.sign(u)*np.minimum(abs(u),abs(w)),0.)[:,0]
            vals=list(intervals(n,D,z['length'],z['ref'],mods))
            for k in mods:
                valid=[r for r in vals if r['accepted']]
                total=sum(x['gt_m'] for x in valid)
                err=sum(abs(r[k]-r['gt_m']) for r in valid)
                rows.append(dict(route=n,kind=scenario,method=k,total=len(vals),accepted=len(valid),meters=total,err_m=err,wape=100*err/total if total else np.nan))
                if scenario=='clean':print(n,k,len(valid),len(vals),round(rows[-1]['wape'],2))
    save('camera-control.csv',rows)
if __name__=='__main__':check()
