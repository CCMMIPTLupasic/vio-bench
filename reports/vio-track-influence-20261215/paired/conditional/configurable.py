from pathlib import Path
p=Path('effects.py')
s=p.read_text().replace("            poses={","            K+=['sharedpixel','sharedperm0','sharedperm1']\n            poses={")
s=s.replace("            if 'shared' in poses:","            if 'shared' in poses and ds in ('m3ed','rosario'):")
s=s.replace("                assert ds not in ('m3ed','rosario') or 'shared' in poses","                assert 'shared' in poses\n                assert ds!='m3ed' or {'sharedpixel','sharedperm0','sharedperm1'}.issubset(poses)")
s=s.replace("('full','shared')]","('full','shared'),('sharedpixel','shared'),('sharedperm0','shared'),('sharedperm1','shared')]")
p.write_text(s)
for k in ('verify','package'):
 p=Path(k+'.py');p.write_text(p.read_text().replace("'summary.csv','checks.json'","'mix.csv','summary.csv','checks.json'").replace("'analyze','rolling'","'analyze','mix','rolling'"))
p=Path('reproduce.py');p.write_text(p.read_text().replace('run(complete=True)','run(complete=True)\nimport mix\nmix.run()'))
p=Path('paper.py')
p.write_text(p.read_text().replace('ковариация видимых оценок одной координаты','ковариация оценок положения точки на кадре').replace('глубина и смещение','глубина и смещение гироскопа'))
