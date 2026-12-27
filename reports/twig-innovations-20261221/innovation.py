"""One-sided online adaptation of a scalar random walk from motion innovations.
Input rows contain the scale contrast, its proxy information, dt and an unused legacy discount.
"""
import numpy as np
from collections import deque
from math import sqrt

def adapt(z,h,mode='cal',span=6.,q=.005,px=True):
    init=(.30 if px else .05)**2
    rate=(q/.15 if px else q)**2
    state=0.;P=init
    trace=np.zeros((len(z),6))
    # No GT or route-level statistics. A six-second lag separates source contrasts.
    history=deque();lag=deque();clock=0.;I=B=0.
    num=den=0.;prev=None
    for i,(y,w,dt,_) in enumerate(z):
        if not dt:
            state=0.;P=init;I=B=0.;num=den=0.;clock=0.
            history.clear();lag.clear();prev=None
            continue
        H=-h[i] if px else 1.
        clock+=dt;P+=rate*dt
        j=w*H*H;u=w*H*y
        # Causal estimate of relative observation variance. At constant state
        # (y/H - y_old/H_old)^2 divided by the combined inverse information
        # estimates the unknown multiplier for the native contrast precision.
        a=j*3./dt
        while lag and lag[0][0]<clock-6.-1e-8:prev=lag.popleft()
        if prev is not None and a>0 and prev[2]>0:
            num+=dt*(y/H-prev[1])**2/(1/a+1/prev[2]);den+=dt
        lag.append((clock,y/H,a))
        history.append((clock,j,u,state,P))
        I+=j;B+=u
        while history and history[0][0]<=clock-span+1e-8:
            _,jo,uo,_,_=history.popleft();I-=jo;B-=uo
        multiplier=(3.+num)/(3.+den)
        delta=0.;excess=0.;D=0.;stat=0.
        if I>1.e-10 and clock>=span:
            D=B/I-state
            R=(1. if mode=='nominal' else multiplier)/I
            stat=D*D/(P+R)
            # Convert estimated unexplained squared displacement to incremental Q.
            excess=max(0.,D*D-R-P)
            if mode in ('nominal','cal'):delta=excess*dt/span
            if mode=='soft':delta=D*D*(stat/(1+stat))**2*dt/span
            if mode=='limited':delta=min(excess,init)*dt/span
            if mode in ('cross','strength','opposite','switch','jump'):
                # Estimate prior at the beginning of the comparison window,
                # to avoid comparing its mean to its own posterior.
                old,V=history[0][-2:]; recent=B/I
                V=multiplier*(V+rate*span)
                D=recent-old
                stat=D*D/(V+R)
                # Empirical second moment of the change, discounted by
                # evidence for nonzero old and new states.
                strength=old**2/(old**2+V)*recent**2/(recent**2+R)
                excess=max(0.,D*D-R-V)
                if mode=='cross':delta=excess*strength*dt/span
                if mode=='strength':delta=excess*strength**2*dt/span
                if mode=='opposite' and old*recent<0:delta=excess*strength*dt/span
                if mode=='switch' and old*recent<0:delta=excess*strength**2*dt/span
                if mode=='jump' and old*recent<0:delta=4.*(-old*recent)*strength*dt/span
        P+=delta
        P/=1+j*P
        state+=P*(u-j*state)
        trace[i]=[H*state,P,delta,multiplier,stat,D]
    return trace
