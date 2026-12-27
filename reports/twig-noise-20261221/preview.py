import fitz
from PIL import Image
doc=fitz.open('TWIG-noise.pdf')
thumb=Image.new('RGB',(1018,1278),'#aaaaaa')
for i,page in enumerate(doc):
    pix=page.get_pixmap(matrix=fitz.Matrix(.75,.75))
    thumb.paste(Image.frombytes('RGB',(pix.width,pix.height)),(509*(i%2),639*(i//2))) if False else thumb.paste(Image.frombytes('RGB',(pix.width,pix.height),pix.samples),(509*(i%2),639*(i//2)))
    print(i,max(line['bbox'][2] for b in page.get_text('dict')['blocks'] for line in b.get('lines',[])),page.rect.width)
thumb.save('preview.png')
