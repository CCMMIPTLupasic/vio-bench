import csv,statistics,sys
rows=list(csv.DictReader(open(sys.argv[1] if len(sys.argv)>1 else 'tiltevidence.csv')))
ds=['m3ed','city','sand','ponds','winter','summer','park','garden','rosario','rough','grass1','grass2']
dct={(r['model'],r['ds'],r['variant']):r for r in rows}
def select(m,k,v='main'):return [float(dct[(m,d,v)][k]) for d in ds if (m,d,v) in dct]
def gain(m,k,v='main'):return [100*(1-x/y) for x,y in zip(select(m,k,v),select('deployed',k,v))]
print('model           APE mean max_loss,  across10 mean max_loss, wide APE mean max_loss,   APE gains M3ED City Sand Ponds Winter Summer Park Garden Rosario Rough Grass1 Grass2,  across10 city')
for m in dict.fromkeys(r['model'] for r in rows):
 a=gain(m,'ape');b=gain(m,'across10');c=gain(m,'ape','wide')
 print(f'{m:16s}',*['%5.2f'%v for v in [statistics.mean(a),min(a),statistics.mean(b),min(b),statistics.mean(c),min(c)]],'|',*['%.1f'%v for v in a], '| %.3f'%select(m,'across10')[1])
