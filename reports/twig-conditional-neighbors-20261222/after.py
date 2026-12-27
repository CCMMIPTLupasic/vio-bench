"""Refit distributions using only surviving forward KLT anchors on other routes."""
from conditional import *
def selected_data(n):
    z=read_route(n)
    mask=z['mask']['klt']
    return dict(X=z['X'],ids=z['ids'][mask],y=z['y'][mask])
def refit(n):
    a=read_route(n)
    train=[selected_data(k) for k in forests if k!=n]
    out=[];models={}
    for j,axis in enumerate(AXES):
        y=a['y'][:,j]
        for m,d in FEATURES.items():
            b=fit(train,d,j);nu=b[-1]
            models[m+'_'+axis]=b
            s=predict(a['X'][a['ids']],b)
            if m=='center':base=nll(y,s,nu)
            for g,sel in a['mask'].items():
                out.append(dist_stats(n,m,axis,g,y[sel],s[sel],nu,a['frame'][sel],base[sel]))
    np.savez('fits/'+n+'-after',**models)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(2) as p:save('after',sum(p.map(refit,forests),[]))
