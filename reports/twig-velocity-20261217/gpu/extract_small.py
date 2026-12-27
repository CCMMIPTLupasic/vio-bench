import sys,zipfile,io,csv
with zipfile.ZipFile(sys.argv[1]) as z:
 for label in ('contrast','force','sensor','linktest','shrink'):
    rows=[]
    for f in sorted(z.namelist()):
        if f.startswith(label+'-') and f.endswith('.csv'):rows.extend(csv.DictReader(io.TextIOWrapper(z.open(f))))
    if rows:
        with open(label+'.csv','w') as fp:
            w=csv.DictWriter(fp,rows[0]);w.writeheader();w.writerows(rows)
