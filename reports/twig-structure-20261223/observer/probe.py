from replay import *
a=load()
rows=[evaluate(a,m,prefix='probe-') for m in ['paired','paired_neighbor','paired_all']]
with open('probe.csv','w')as f:
    writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)
