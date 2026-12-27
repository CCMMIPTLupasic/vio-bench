from pathlib import Path
import fitz,sys
d=Path(__file__).absolute().parent
pdf=fitz.open(d/'twig-spatial.pdf')
j=0
for i,p in enumerate(pdf):
    txt=p.get_text()
    assert len(txt)>220
    for b in p.get_text('blocks'):
        if b[0]<10 or b[2]>p.rect.width-10 or b[1]<8 or b[3]>p.rect.height-6:print('edge',i+1,b[:4],b[4][:52])
    # Check nearby independent text objects, skipping math glyphs within one block.
    words=p.get_text('words')
    for k,a in enumerate(words):
        for b in words[:k]:
            if a[5]==b[5]:continue
            u,v=fitz.Rect(a[:4]),fitz.Rect(b[:4])
            area=abs(u&v)
            if min(abs(u),abs(v))>5 and area/min(abs(u),abs(v))>.23:
                if j<12:print('possible overlap',i+1,a[4],b[4],round(area))
                j+=1
    p.get_pixmap(matrix=fitz.Matrix(.95,.95)).save(d/f'view-{i+1}.png')
print('pages',len(pdf),'check overlaps',j)
