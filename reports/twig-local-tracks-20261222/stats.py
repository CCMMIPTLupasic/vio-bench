import numpy as np,csv
def save(name,rows):
    with open(name+'.csv','w')as f:
        out=csv.DictWriter(f,rows[0]);out.writeheader();out.writerows(rows)
