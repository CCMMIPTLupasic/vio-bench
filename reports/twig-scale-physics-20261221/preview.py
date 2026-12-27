import fitz
from PIL import Image
doc=fitz.open('TWIG-IMU.pdf')
thumb=Image.new('RGB',(874,1098),'#aaaaaa')
for i,page in enumerate(doc):
    pix=page.get_pixmap(matrix=fitz.Matrix(.65,.65))
    thumb.paste(Image.frombytes('RGB',(pix.width,pix.height),pix.samples),(437*(i%2),549*(i//2)))
    print(i,max(line['bbox'][2] for b in page.get_text('dict')['blocks'] for line in b.get('lines',[])),page.rect.width)
thumb.save('preview.png')
