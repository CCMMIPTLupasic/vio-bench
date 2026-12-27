import fitz
from PIL import Image
doc=fitz.open('TWIG-factors.pdf')
assert len(doc)==16
im=Image.new('RGB',(4*317,4*400),'#cdd7db')
for i,page in enumerate(doc):
    p=page.get_pixmap(matrix=fitz.Matrix(.456,.456),alpha=False)
    m=Image.frombytes("RGB",(p.width,p.height),p.samples)
    im.paste(m,(4+i%4*317,5+i//4*400))
    assert len(page.get_text())>420
im.save('preview.png')
print('pages',len(doc),'links',sum(len(p.get_links())for p in doc))
