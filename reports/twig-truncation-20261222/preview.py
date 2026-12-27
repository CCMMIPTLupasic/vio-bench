import fitz
from PIL import Image
doc=fitz.open('TWIG-conditional.pdf')
out=Image.new('RGB',(2*620,1*780),'#eee')
for j,page in enumerate(doc):
    p=page.get_pixmap(matrix=fitz.Matrix(.91,.91))
    out.paste(Image.frombytes('RGB',(p.width,p.height),p.samples),((j%2)*620,(j//2)*780))
print(len(doc),len(doc[-1].get_links()))
out.save('montage.png')
