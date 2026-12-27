import fitz
from PIL import Image
doc=fitz.open('TWIG-dependencies.pdf')
out=Image.new('RGB',(3*317,3*397),'#eee')
for j,page in enumerate(doc):
    p=page.get_pixmap(matrix=fitz.Matrix(.46,.46))
    out.paste(Image.frombytes('RGB',(p.width,p.height),p.samples),((j%3)*317,(j//3)*397))
print(len(doc),len(doc[-1].get_links()))
out.save('montage.png')
