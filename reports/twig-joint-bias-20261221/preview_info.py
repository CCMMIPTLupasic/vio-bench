import fitz
from PIL import Image
doc=fitz.open("TWIG-error-models.pdf")
assert len(doc)==5
print('Links',len(doc[-1].get_links()))
out=Image.new("RGB",(1248,1040),"#eef2f3")
for i,p in enumerate(doc):
 a=p.get_pixmap(matrix=fitz.Matrix(.6,.6));out.paste(Image.frombytes("RGB",(a.width,a.height),a.samples),(416*(i%3),520*(i//3)))
out.save("preview.png")
