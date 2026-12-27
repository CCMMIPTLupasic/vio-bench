"""Average weight for each age from the first split only. No detector extras at inference."""
from nav import *
def train():
    rows=[]
    for n in names:
        a=load(n);z=transverse(a)
        h=np.maximum(np.nan_to_num(z),past(a,z))
        w=1/(1+(h/2)**2)
        q=a['rho']>0
        for age in range(1,31):
            keep=q&(a['age']==age)
            rows.append(dict(route=n,age=age,N=keep.sum(),weight=w[keep].mean() if keep.any() else np.nan))
    return rows
if __name__=='__main__':
    import os
    rows=train();save('curves',rows)
    os.chdir('validate')
    out=[]
    shared=np.array([1.]+[np.nanmean([r["weight"] for r in rows if r["age"]==age]) for age in range(1,31)])
    for n in names:
        curve=np.array([1.]+[np.nanmean([r['weight']for r in rows if r['route']!=n and r['age']==age]) for age in range(1,31)])
        assert np.isfinite(curve).all()
        def controls(a,mask,ix):
            return dict(transfer=curve[a['age'][mask]],shared=shared[a['age'][mask]])
        for window in (30,9):out+=nav(n,window,controls)
    save('transfer',out)
