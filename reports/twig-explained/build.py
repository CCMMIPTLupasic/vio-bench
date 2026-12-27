"""One content source -> PDF slides, editable PowerPoint, and speaker's notes PDF."""
import io,json,math,sys
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib import mathtext
from PIL import Image
import fitz
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from pptx import Presentation
from pptx.util import Pt
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.dml.color import RGBColor
from content import PAGES
plt.rcParams['savefig.transparent']=True
ROOT=Path.cwd()
assets=Path('art');assets.mkdir(exist_ok=True)
for font,post in [('A',''),('B',' Bold')]:
 fm.registerFont(TTFont(font,'fonts/DejaVuSans'+('-Bold' if font=='B' else '')+'.ttf'))
C=dict(ink='203D42',teal='00796B',blue='416C87',grey='526E73',edge='B9CECA',light='E5F2ED',white='FFFFFF',rust='C66332')
def hc(k):return HexColor('#'+C.get(k,k))
def rgb(k):return RGBColor.from_string(C.get(k,k))
def text(c,x,y,s,size=18,b=False,color='ink'):
 c.setFillColor(hc(color));c.setFont('B'if b else 'A',size);c.drawString(x,y,s)
def art(name,fn,w=550,h=155):
 buf=io.BytesIO();c=canvas.Canvas(buf,pagesize=(w,h));c.setLineCap(1);c.setLineJoin(1)
 fn(c);c.showPage();c.save()
 pdf=fitz.open(stream=buf.getvalue(),filetype='pdf')
 pdf[0].get_pixmap(matrix=fitz.Matrix(3,3),alpha=True).save(assets/(name+'.png'))
def node(c,x,y,w,h,title,sub,color='teal'):
 c.setStrokeColor(hc('edge'));c.setFillColor(hc('light'if color=='teal'else 'white'));c.roundRect(x,y,w,h,12,fill=1)
 text(c,x+12,y+h-27,title,19,True,color)
 if sub:text(c,x+12,y+16,sub,15)
def link(c,x,y,a,b,color='teal',width=2):
 c.setStrokeColor(hc(color));c.setLineWidth(width);c.line(x,y,a,b)
 v=np.array([a-x,b-y],float);v/=max(np.linalg.norm(v),1e-10);u=np.array([-v[1],v[0]])
 for sign in (-1,1):
  z=np.array([a,b])-8*v+sign*4*u;c.line(a,b,*z)
def pipeline(c):
 node(c,0,89,157,63,'Треки и глубина','Камера','blue')
 node(c,0,3,157,63,'Угловая скорость','Гироскоп','blue')
 node(c,200,40,164,92,'Общий граф','Tᵢ, ρₗ, b')
 node(c,411,45,138,84,'Уточнения','Шаг и курс','blue')
 link(c,157,117,199,99);link(c,157,34,199,66);link(c,365,86,410,86)
art('pipeline',pipeline)
def factor(c):
 for x in [30,210,390]:
  node(c,x,50,120,56,'T'+str([30,210,390].index(x)), '','blue')
 c.setFillColor(hc('teal'));c.circle(270,15,12,fill=1,stroke=0);text(c,291,9,'b',20,True,'teal')
 c.setFillColor(hc('rust'));c.circle(270,144,10,fill=1,stroke=0);text(c,290,137,'ρₗ',20,True,'rust')
 for x in [90,270,450]:
  c.setLineWidth(2);c.setStrokeColor(hc('rust'));c.line(x,108,270,134)
 for a in [150,330]:
  c.setStrokeColor(hc('teal'));c.setLineWidth(2);c.line(a,78,a+60,78);c.line(a+30,78,270,27)
  c.setFillColor(hc('teal'));c.rect(a+25,73,10,10,stroke=0,fill=1)
 text(c,4,0,'Оранжевое — визуальные связи, зелёное — гироскоп.',15,color='grey')
art('graph',factor,h=170)
def triple(c):
 p=[(50,45),(258,100),(491,54)]
 for i,(x,y)in enumerate(p):
  c.setFillColor(hc('teal'));c.circle(x,y,9,fill=1,stroke=0);text(c,x-15,y-32,'T'+str(i),18,True)
 link(c,63,49,245,96);link(c,271,98,478,56)
 text(c,132,88,'s · Δp₀',18,True);text(c,349,103,'s · Δp₁',18,True)
 text(c,210,136,'Общий масштаб s',18,True,'teal')
art('triple',triple,h=164)
def ellipse():
 fig,ax=plt.subplots(figsize=(6,2.1),layout='constrained')
 ax.scatter([10,12,14],[1,1,1],color='#00796B',s=55)
 ax.add_patch(Ellipse((12,1),2*np.sqrt(5),2,facecolor='#DDEFE8',edgecolor='#416C87',alpha=.6,zorder=0))
 ax.axhline(1,color='#B9CECA',lw=1);ax.axvline(12,color='#B9CECA',lw=1)
 ax.set(xlim=(7,17),ylim=(-.65,2.65),xlabel='u, пиксели',ylabel='v, пиксели');ax.set_yticks([0,1,2])
 for k in ['top','right']:ax.spines[k].set_visible(False)
 fig.savefig(assets/'ellipse.png',dpi=180,transparent=True);plt.close(fig)
ellipse()

class Deck:
 def __init__(self):
  self.c=canvas.Canvas('TWIG-VIO-explained.pdf',pagesize=(1280,720))
  self.c.setTitle('TWIG-VIO — переменные, веса и оптимизация')
  self.p=Presentation();self.p.slide_width=Pt(960);self.p.slide_height=Pt(540)
  self.p.core_properties.title='TWIG-VIO — переменные, веса и оптимизация'
  self.overflows=[]
 def box(self,x,y,w,h,fill='white',border='edge',r=20):
  c=self.c;c.setFillColor(hc(fill));c.setStrokeColor(hc(border));c.setLineWidth(1)
  c.roundRect(x,720-y-h,w,h,r,fill=1,stroke=1)
  sh=self.s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Pt(.75*x),Pt(.75*y),Pt(.75*w),Pt(.75*h))
  sh.fill.solid();sh.fill.fore_color.rgb=rgb(fill);sh.line.color.rgb=rgb(border);sh.line.width=Pt(.75)
  sh.adjustments[0]=r/min(w,h)
 def image(self,f,x,y,w,h):
  self.c.drawImage(str(f),x,720-y-h,w,h,mask='auto')
  self.s.shapes.add_picture(str(f),Pt(x*.75),Pt(y*.75),Pt(w*.75),Pt(h*.75))
 def tx(self,s,x,y,width,size=19,bold=False,color='ink',leading=None):
  lines=[]
  for para in s.split('\n'):
   lines.extend(simpleSplit(para,'B'if bold else 'A',size,width)if para else [''])
  leading=leading or size*1.25
  for i,t in enumerate(lines):
   yy=y+i*leading;self.c.setFillColor(hc(color));self.c.setFont('B'if bold else 'A',size);self.c.drawString(x,720-yy-.91*size,t)
   ob=self.s.shapes.add_textbox(Pt(x*.75),Pt((yy-size*.04)*.75),Pt((width+5)*.75),Pt((size*1.27)*.75))
   tf=ob.text_frame;tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
   tf.word_wrap=False;tf.auto_size=None;tf.vertical_anchor=MSO_ANCHOR.TOP
   p=tf.paragraphs[0];p.space_before=p.space_after=0;p.line_spacing=1.
   r=p.add_run();r.text=t;r.font.name='DejaVu Sans';r.font.size=Pt(size*.75);r.font.bold=bold;r.font.color.rgb=rgb(color)
   if yy+size>653 and 150<y<650:self.overflows.append((self.index,t,yy+size))
  return y+len(lines)*leading
 def formula(self,eq,i,y):
  file=assets/f'e{self.index:02}_{i}.png'
  mathtext.math_to_image('$'+eq+'$',file,prop=__import__('matplotlib').font_manager.FontProperties(size=26),dpi=240,format='png',color='#203D42')
  im=Image.open(file);w,h=im.size
  sc=min(548/w,72/240)
  w,h=w*sc,h*sc
  self.image(file,62+(550-w)/2,y,w,h)
  return y+h+18
 def slide(self,d,index):
  self.index=index;self.s=self.p.slides.add_slide(self.p.slide_layouts[6])
  self.image('back.jpg',0,0,1280,720)
  self.tx(d['title'],48,29,1160,34,True)
  self.tx(d['lead'],48,92,1184,20,color='grey')
  self.tx(f'TWIG-VIO   /   BALANCED',48,685,500,14,True,'teal')
  self.tx(f'{index:02} / {len(PAGES):02}',1155,685,90,14,True,'teal')
  self.tx(d['code'],48,658,1150,13,color='grey')
  for j,(a,b)in enumerate(d['definitions']):
   yy=155+j*161
   self.box(657,yy,575,147,'white')
   h=self.tx(a,677,yy+17,533,21,True,'teal')
   end=self.tx(b,677,h+8,533,19,leading=24)
   if end>yy+143:self.overflows.append((index,'definition '+a,end-(yy+143)))
  y=160
  for i,f in enumerate(d['equations']):y=self.formula(f,i,y)
  visual=d.get('visual')
  if visual:
   f=Path('points.jpg')if visual=='tracks'else assets/(visual+'.png')
   im=Image.open(f);wi,he=im.size
   maxh=185 if visual in ['tracks','ellipse']else 165
   if len(d['equations'])>=2:maxh=118
   hh=min(maxh,he*550/wi);ww=hh*wi/he
   self.image(f,62+(550-ww)/2,y,ww,hh);y+=hh+16
  self.tx(d['body'],62,y+6,550,19,leading=25)
  self.s.notes_slide.notes_text_frame.text=d['notes']+'\n\nСвязь с кодом\n'+d['code']
  self.c.showPage()
 def finish(self):
  self.c.save();self.p.save('TWIG-VIO-explained.pptx')
  if self.overflows:print('OVERFLOWS',self.overflows)
deck=Deck()
for i,p in enumerate(PAGES,1):deck.slide(p,i)
deck.finish()
Path('content.json').write_text(json.dumps(PAGES,ensure_ascii=False,indent=2))
# Lecture handout. One page of readable notes per slide.
c=canvas.Canvas('TWIG-VIO-explained-notes.pdf',pagesize=(640,905))
c.setTitle('TWIG-VIO — пояснения к переменным и оптимизации')
slides=fitz.open('TWIG-VIO-explained.pdf')
for i,d in enumerate(PAGES,1):
 text(c,35,872,'TWIG-VIO    /    Пояснения к схеме',12,True,'teal')
 title=simpleSplit(d['title'],'B',21,568)
 y=837
 for t in title:text(c,35,y,t,21,True);y-=26
 pix=slides[i-1].get_pixmap(matrix=fitz.Matrix(.65,.65),alpha=False)
 buf=io.BytesIO(pix.tobytes('png'))
 from reportlab.lib.utils import ImageReader
 hh=310;y-=hh+15;c.drawImage(ImageReader(buf),35,y,570,hh)
 y-=23
 for s in simpleSplit(d['notes'],'A',13.5,568):
  text(c,35,y,s,13.5);y-=18
  if y<86:
   print('NOTES OVER',i,y);break
 y-=17
 for s in simpleSplit('Код · '+d['code'],'A',10.8,568):text(c,35,y,s,10.8,color='grey');y-=14
 text(c,35,25,'Конвенции и упрощения пояснены рядом с соответствующими формулами.',9.5,color='grey')
 text(c,563,25,f'{i:02} / {len(PAGES):02}',10,True,'teal');c.showPage()
c.save()
# Compact visual check.
out=Image.new('RGB',(4*384,5*216),'#d0e0dc')
for i,p in enumerate(slides):
 pix=p.get_pixmap(matrix=fitz.Matrix(.3,.3),alpha=False)
 out.paste(Image.frombytes('RGB',(pix.width,pix.height),pix.samples),(i%4*384,i//4*216))
out.save('contact.jpg',quality=93)
for k in [0,6,8,11,15,16]:
 slides[k].get_pixmap(matrix=fitz.Matrix(.85,.85)).save(f'page{k+1}.png')
print('Built',len(slides),'slides, pptx and notes')
