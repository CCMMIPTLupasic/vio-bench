from holdout import *
import time
for n in TEST:
    for _ in range(120):
        if Path('runs/'+n+'-joint20.csv').exists():break
        time.sleep(2)
    a=cached(n)
    for k in ['common','centered','positive','shuffle','no_speed','no_gyro','no_depth','no_pixel']:
        if not Path('runs/'+n+'-'+k+'.csv').exists():run(n,k,a)
