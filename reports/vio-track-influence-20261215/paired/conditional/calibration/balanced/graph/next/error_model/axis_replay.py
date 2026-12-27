"""Exploratory veto. Feed per-update gains through the same publisher."""
from angular import *
from tools.native_joint.turn_gain import TurnGain
from run_stream import replay
from score import score

def trial(n):
    a=load(n,'main')
    sig=[r for r in csv.DictReader(open('axis.csv')) if r['ds']==n and ((n=='rosario' and r['case']=='clean') or (n=='park' and r['case']=='graph' and float(r['delta'])==.03))]
    for threshold in (0,1,2,3):
        for repeat in ([1,2] if threshold in (1,2) else [1]):
            original=TurnGain.update
            logs=iter(sig)
            previous=0.
            def apply(self):
                nonlocal previous
                original(self)
                row=next(logs)
                assert abs(float(row['t'])-(self.last-a['native'][0,0]))<1.e-6
                proposed=float(row['gain']) if threshold==0 or float(row["z"])>=threshold else 0.
                self.gain=proposed if repeat==1 or proposed*previous>0 else 0.
                previous=proposed
            TurnGain.update=apply
            try:p,y,h=replay(a,'balanced-turn')
            finally:TurnGain.update=original
            q,_=score(n,a,p,y)
            yield dict(ds=n,case=sig[0]['case'],delta=sig[0]['delta'],threshold=threshold,repeat=repeat,count=np.count_nonzero(h[:,-1]),ape=q['ape'],end=q['end'])
if __name__=='__main__':
    import sys
    n=sys.argv[1]
    data=list(trial(n));save(n+'-veto.csv',data)
    for r in data:print(n,r['threshold'],r['repeat'],r['count'],round(r['ape'],4))
