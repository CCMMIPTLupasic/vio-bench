import fitz,sys
from PIL import Image
doc=fitz.open(sys.argv[1])
a=Image.new('RGB',(960,305*((len(doc)+1)//2)),(220,226,228))
for i,p in enumerate(doc):
 pix=p.get_pixmap(matrix=fitz.Matrix(.51,.51))
 im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
 a.paste(im,((i%2)*480,(i//2)*305))
 for block in p.get_text('blocks'):
  if block[2]>p.rect.width-12 or block[0]<10 or block[3]>p.rect.height-5:print(i,block[:4],block[4][:45])
a.save('contact.png')
