from summarize import *
from horizon import routes
for k,n in [('roles',30),('horizon',234),('summary',18),('selection',156),('partial',48),('probability',144),('dependence',18)]:
 a=read(k);assert len(a)==n
 if k in ['selection','horizon']:
  assert all(float(r['step'])<1.e-5 and np.isfinite(float(r['ape'])) for r in a)
for n in routes:
 rows=[r for r in read('horizon') if r['route']==n and r['pool']=='common']
 for r in rows[:13]:
  b=next(x for x in rows if x['tracker']=='klt'and x['mode']==r['mode']and x['seed']==r['seed'])
  assert all(r[k]==b[k]for k in ['N','poses','edges','long_share'])
 a=[r for r in read('selection') if r['route']==n and r['pool']=='common'and r['tracker']=='klt']
 assert val(a,'one_gyro')>val(a,'random')
 assert len(set(r['N']for r in a if r['mode'] in ['one_gyro','random']))==1
 if n in routes[:4]:
  for s in read('summary'):
   if s['route']==n:
    assert float(s['ape_max2'])<min(float(s['ape_max9']),float(s['ape_equal9']))
    assert float(s['scale_max9'])>max(1,float(s['scale_max2']))
print('OK')
