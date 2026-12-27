"""Predictions without reference poses. Packets may include both track directions."""
from learn import predictors
from conditional import predict
import numpy as np

def evaluate_scale(model,x,features,mode):
    s=predict(x,model[features+'_cross'])
    a=predict(x,model[features+'_along'])
    unit=np.ones(len(s))
    return np.column_stack(dict(iso=(s,s),cross=(s,unit),along=(unit,a),dual=(s,a))[mode])

def predict_packet(n,m):
    stage,features,mode=m.split('-')
    z=np.load('measurements/'+n+'-stencil.npz')
    obs=np.load('inputs/'+n+'-obs.npz')
    rows=np.split(obs['rows'],obs['cut'][:-1])
    keys=z['keys']
    x=predictors(np.vstack([rows[k//2]for k in keys]),z['data'])
    model=np.load('fits/'+n+('-after' if stage=='post' else '')+'.npz')
    if stage=='shift':
        from location import correction,vector
        d,k=vector(z['data'])
        delta=correction(d,np.load('fits/location.npz')[n])
        scales=evaluate_scale(np.load('fits/'+n+'-after.npz'),x,'full','dual')
        f=np.column_stack([scales,delta,np.full(len(x),features=='normal'),np.full(len(x),mode=='weighted')])
    else:
        f=evaluate_scale(model,x,features,mode)
    return dict(zip(keys,np.split(f,z['cuts'][1:-1])))
