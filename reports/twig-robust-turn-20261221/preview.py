import fitz
from PIL import Image
doc=fitz.open("TWIG-robust-turn.pdf")
out=Image.new("RGB",(1040,1300),"#eef2f3")
for i,p in enumerate(doc):
 a=p.get_pixmap(matrix=fitz.Matrix(.755,.755));out.paste(Image.frombytes("RGB",(a.width,a.height),a.samples),(520*(i%2),650*(i//2)))
out.save("preview.png")
