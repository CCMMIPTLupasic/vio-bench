"""One fixed configuration, matched timestamps and both single-component controls."""
from attitude import *
from experiment_offset import independent
from tables import readfile

def compare():
    rows=[];att=[];parts=[]
    for n in routes:
        a=load(n);s=np.load('paths/'+n+'-strict.npz')['p'];r=e.score(a,s)
        e.validate(s,np.load('gated_turn/'+n+'-4.npz')['p'])
        b=e.score(a,a['live']);u=e.score(a,np.load('paths/'+n+'-smooth-motion4.npz')['p'])
        first,=[x for x in readfile('strict-cold.csv') if x['route']==n and float(x['fraction'])==0]
        verified,=[x for x in readfile('candidate-strict.csv') if x['route']==n]
        assert int(verified['pairs'])==b['paired']==r['paired']==u['paired']
        np.testing.assert_allclose([float(first['reference']),float(first['both']),float(verified['turn']),float(first['no_scale_reference'])],[u['ape'],r['ape'],r['ape'],b['ape']],rtol=0.,atol=1.e-7)
        k,v=independent(a,s)
        assert k==r['paired'] and abs(v-r['ape'])<1.e-8
        if n in ('m3ed','sand','ponds','city'):
            att.extend(calculate(n,a,s,'strict'))
            parts.extend(cmp(n,a,s,'strict'))
        rows.append(dict(route=n,poses=r['poses'],paired=r['paired'],start_s=s[0,0],end_s=s[-1,0],observer=b['ape'],only_turn=float(first['no_scale_both']),guard=u['ape'],turn=r['ape'],pct=100*(r['ape']/b['ape']-1),course_pct=100*(r['ape']/u['ape']-1),base_p95=b['p95'],p95=r['p95'],base_along=b['along10'],scale_along=u['along10'],along=r['along10'],base_across=b['across10'],scale_across=u['across10'],across=r['across10']))
    save('comparison.csv',rows);save('strict-attitude.csv',att);save('strict-breakdown.csv',parts)
    print('matched',sum(x['paired'] for x in rows),'of',sum(x['poses'] for x in rows))
    for power in ('0','2','4'):
        r=[x for x in readfile('gated-turn.csv') if x['power']==power and x['kind']!='clean']
        assert len(r)==84
        print(power,sum(float(x['delta'])< -5 for x in r),sum(float(x['delta'])>5 for x in r))
if __name__=='__main__':compare()
