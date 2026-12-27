import fitz
from PIL import Image
doc=fitz.open('TWIG-depth-tracker.pdf')
out=Image.new('RGB',(2*504,2*635),'#eee')
for j,page in enumerate(doc):
    p=page.get_pixmap(matrix=fitz.Matrix(.74,.74))
    out.paste(Image.frombytes('RGB',(p.width,p.height),p.samples),((j%2)*504,(j//2)*635))
print(len(doc),len(doc[-1].get_links()))
out.save('montage.png')
