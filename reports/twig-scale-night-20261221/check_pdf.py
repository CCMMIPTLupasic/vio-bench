"""Static text, layout and metric checks, plus detailed thumbnails."""
from pathlib import Path
import fitz,csv,sys
from PIL import Image
doc=fitz.open("TWIG-stereo.pdf")
def read(name):return list(csv.DictReader(open(name+'.csv')))
selected=[0,7,8,9,10,len(doc)-2]
thumb=Image.new('RGB',(1264,447*3),'#EEE')
for page in doc:
    t=page.get_text()
    assert 'TWIG' in t and '21.12.2026' in t and '\ufffd' not in t
    spans=[s for b in page.get_text('dict')['blocks'] if b['type']==0 for l in b['lines'] for s in l['spans'] if s['text'].strip()]
    for idx,s in enumerate(spans):
        u=fitz.Rect(s['bbox'])
        assert page.rect.contains(u),s['text']
        for q in spans[:idx]:
            v=fitz.Rect(q['bbox']);r=u&v
            if r.width>.5 and r.height>1.0:print('overlap',page.number+1,s['text'],q['text'],r.width,r.height)
    if page.number in selected:
        k=selected.index(page.number)
        a=page.get_pixmap(matrix=fitz.Matrix(.75,.75))
        thumb.paste(Image.frombytes('RGB',(a.width,a.height),a.samples),(632*(k%2),447*(k//2)))
for r in read('comparison'):
    label='{:.2f}' if r['route'] in ['sand','m3ed','ponds','city'] else '{:.4f}'
    assert label.format(float(r['turn'])).replace('.',',') in doc[0].get_text()
for r in read('candidate'):
    n=r['route']
    for table,key,filters in [('candidate-cold','both',{'fraction':'0.0'}),('klt-turn','ape',{'source':'both'}),('paired-turn','turn',{'kind':'clean'})]:
        row,=[v for v in read(table) if v['route']==n and all(v[k]==f for k,f in filters.items())]
        assert abs(float(row[key])-float(r['turn']))<1e-7
    assert float(r['maxpos'])<1.e-6 and float(r['maxrot'])<1.e-6
    label='{:.2f}' if n in ['sand','m3ed','ponds','city'] else '{:.4f}'
assert sum(int(x['pairs']) for x in read('candidate'))==8156
assert len(read('candidate-cold'))==77
assert len(read('klt-turn-stress'))==385
if '--draft' not in sys.argv:
    assert len(read('paced-summary'))==4 and len(read('smooth-full'))==6144
    assert len(doc)>=20
thumb.save('inspect.png')
print('verified',len(doc),'pages')
