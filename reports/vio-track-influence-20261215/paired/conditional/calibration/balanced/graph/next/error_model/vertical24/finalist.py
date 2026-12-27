"""Common settings for all sensor rigs and profiles."""
from complement import *
def parameters(key):
    if key=='ref':return None
    if key=='oldband':return Vertical()
    if key=='bandonly':return Blend(smooth=1.5,tau=5.,phase=0.,fast_phase=0.)
    if key=='delay':return Blend(smooth=1.5,tau=5.,phase=0.,fast_sec=8.)
    if key=='short':return Blend(smooth=1.5,tau=5.,phase=0.,fast_sec=5.)
    if key=='half':return Blend(smooth=1.5,tau=5.,phase=.25,fast_sec=8.)
    if key=='full':return Blend(smooth=1.5,tau=5.,phase=1.,fast_sec=8.)
    if key=='steady':return Blend(phase=0.,fast_sec=8.)
    if key=='constant':return Blend(phase=0.,high=0.,fast_phase=0.,speed=1.e6)
    raise ValueError(key)
def corrected(a,key='delay'):
    v=parameters(key)
    return a['y'] if v is None else rotate(a['post'],v.delta(prep(a)))
def compute(a,vert='delay',metric='sq',smooth='mean',turn=1.):
    y=corrected(a,vert)
    if metric=='none':return y
    o=observations(a,y)
    c=Options(unc=2.)
    if metric=='fixed':c=replace(c,prior='fixed')
    elif metric=='bounded':o=clipped(o)
    elif metric=='linear':c=replace(c,unc=1.)
    elif metric=='scale':c=replace(c,prior='isotropic')
    elif metric=='no_gyro':c=replace(c,gyro=100.)
    elif metric=='no_bias':c=replace(c,ba=1.e-5,bg=1.e-5)
    elif metric=='angle':c=replace(c,unc=0.)
    elif metric!='sq':raise ValueError(metric)
    h,_=history(a,o,c,nlag=4)
    if smooth=='last':return revise(y,h,0,turn=turn)
    if smooth=='decay':return revise(y,h,4,.6,ratio=.6,turn=turn)
    return aggregate(y,h,4,smooth,turn=turn)
def nominate(a):
    rows=[evaluate(a,a['y'],'current')]
    for key in ['ref','oldband','delay','half','short','steady','full']:
        y=corrected(a,key);o=observations(a,y)
        rows.append(evaluate(a,y,key+'-tilt'))
        for m,obs in [('sq',o),('bounded',clipped(o))]:
            h,_=history(a,obs,Options(unc=2.),nlag=4)
            for tag,z in [('last',revise(y,h,0)),('mean',aggregate(y,h,4)),
                            ('step',aggregate(y,h,4,turn=0.)),('decay',revise(y,h,4,.6,ratio=.6))]:
                rows.append(evaluate(a,z,key+'-'+m+'-'+tag))
    return rows
if __name__=='__main__':
    rows=[]
    for v in ['main','wide','recentB','recentA','wideB']:
        for n in routes:
            rows.extend(nominate(load(n,v)))
            write('nominate.csv',rows)
            print(v,n,flush=True)
