"""Fixed protocol for signed rate prior. Use six different M3ED car intervals for the prior."""
import csv
import numpy as np
CAL=('long','penno','hall_day','hall_night','penno_night','ritten')
def value():
    with open('calibration.csv') as f:
        v=[float(r['pct'])/100 for r in csv.DictReader(f) if r['route'] in CAL and int(r['steps'])==10]
    assert len(v)==len(CAL)
    return 1/(1+np.median(v))-1
