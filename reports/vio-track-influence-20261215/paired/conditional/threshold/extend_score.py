from pathlib import Path
p=Path('threshold/score.py')
s=p.read_text().replace("                if ds not in ('m3ed','rosario'):continue","                if ds not in ('m3ed','rosario','winter','summer','garden','park'):continue")
s=s.replace("""        with zipfile.ZipFile(d.parent/'e1.zip') as z:expected=json.loads(z.read('jobs.json'))
        assert len(rows)==len(expected)+5 and all(tuple(job) in scores for job in expected)""","""        expected=[]
        for code in ('e1','e2'):
            with zipfile.ZipFile(d.parent/(code+'.zip')) as z:
                expected.extend(json.loads(z.read('jobs.json')))
        assert len(rows)==len(expected)+9 and all(tuple(job) in scores for job in expected)
        contrasts=[]
        for key in ['shared','permu8','permB8','power4','power16','gate90','gate95','gate99','sharedpixel']:
            t,x=scores['m3ed',key]
            t2,y=scores['m3ed','power8']
            np.testing.assert_array_equal(t,t2)
            contrasts.append(dict(ds='m3ed',src=key,**blocks(t,x-y)))
        write_csv(d/'contrasts.csv',contrasts)
        rec={(r['ds'],r['variant']):r for r in rows}
        table=[]
        import csv
        for r in csv.DictReader((d.parent/'summary.csv').open()):
            if r['variant']!='full': continue
            ds=r['ds']
            a,b=rec[ds,'shared'],rec[ds,'power8']
            table.append(dict(ds=ds,balanced=float(r['ape_m']),q=a['ape_m'],q8=b['ape_m'],gain_mm=1000*(a['ape_m']-b['ape_m']),
                            balanced_step_mm=float(r['mean_2s_mm']),q_step_mm=a['length_mm'],q8_step_mm=b['length_mm'],step_gain_mm=a['length_mm']-b['length_mm'],
                            endpoint_q=a['end_ape_m'],endpoint_q8=b['end_ape_m'],hz=float(r['hz']),fps=b['fps']))
        write_csv(d/'transfer.csv',table)""")
p.write_text(s)
