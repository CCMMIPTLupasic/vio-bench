from shape import *
rows=[]
for n in cams:
    c=dict(np.load(ROOT/f'cache/{n}.npz'))
    edges=c['poses'][::2,0]; t=edges[1:]-edges[0]
    j=len(t)//2
    for fac in (.9,1.1):
        changing=np.full((len(t),1),fac);changing[:j]=2.-fac
        b=signals(c,changing)['b']
        fixed=signals(c,fac)['b']
        # Detect three consecutive correct signs and report whether a constant
        # perturbation would even give that sign here. No GT required.
        for mode,series in [('switch',b),('fixed',fixed)]:
            x=series[j:]*np.sign(1.-fac)
            mask=np.convolve((x>0).astype(int),np.ones(3),mode='valid')>=3
            k=np.flatnonzero(mask)
            delay=t[j+k[0]+2]-t[j-1] if len(k) else ''
            rows.append(dict(route=n,fac_after=fac,mode=mode,before=series[j-1],end=series[-1],time_to_three=delay,horizon=t[-1]-t[j-1]))
            print(n,fac,mode,round(delay,2) if delay else '-',round(series[j-1]*100,2),round(series[-1]*100,2))
save('reversal.csv',rows)
