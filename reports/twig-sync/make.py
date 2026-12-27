from pathlib import Path
import sys,math,io,os
sys.path.insert(0,str(Path('lib').absolute()))
from pptx import Presentation
from pptx.util import Pt
from pptx.enum.shapes import MSO_SHAPE
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
import fitz,numpy as np
from scipy.spatial.transform import Rotation
from zipfile import ZipFile
from xml.etree import ElementTree as ET
for n,suf in [('A',''),('B',' Bold')]:
 fm.registerFont(TTFont(n,'/System/Library/Fonts/Supplemental/Arial'+suf+'.ttf'))
ink='203D42';teal='00796B';blue='416C87';grey='516B70';green='0CC8A3';rust='EF833A';edge='B9CECA';white='FFFFFF';light='E2F2ED'
def col(h):return HexColor('#'+h)
def rgb(h):return RGBColor.from_string(h)
def art(name,w,h,fn):
 buf=io.BytesIO();v=canvas.Canvas(buf,pagesize=(w,h));v.setLineCap(1);v.setLineJoin(1)
 fn(v);v.showPage();v.save()
 z=fitz.open(stream=buf.getvalue(),filetype='pdf');z[0].get_pixmap(matrix=fitz.Matrix(4,4),alpha=True).save(name+'.png')
def diagram(v):
 # Two camera positions with different bearings to the same three points.
 for u,t in [(95,.24),(191,-.21)]:
  for x,y in [(38,125),(153,148),(263,106)]:
   v.setLineWidth(1.35);v.setStrokeColor(col('8FBFB4' if t>0 else '8BAABE'));v.line(u,39,x,y)
 for x,y in [(38,125),(153,148),(263,106)]:
  v.setFillColor(col(teal));v.circle(x,y,5.3,fill=1,stroke=0)
  v.setStrokeColor(col('B0DAD2'));v.circle(x,y,9.3)
 for u,t,color in [(95,-13,blue),(191,14,teal)]:
  v.saveState();v.translate(u,29);v.rotate(t);v.setFillColor(col(color));v.roundRect(-20,-11,40,22,5,fill=1,stroke=0)
  v.rect(-9,9,18,8,fill=1,stroke=0);v.setFillColor(col('FFFFFF'));v.circle(0,0,4,fill=1,stroke=0);v.restoreState()
 v.setStrokeColor(col(ink));v.setLineWidth(2.4);v.line(126,29,160,29);v.line(152,36,160,29);v.line(152,22,160,29)
 v.setLineWidth(1.6);v.setStrokeColor(col(teal));v.bezier(137,6,149,0,162,1,171,8)
 v.line(164,8,171,8);v.line(170,2,171,8)
def tour(v):
 pts=np.load('winter-path.npy')
 v.setFillColor(col(white));v.rect(0,0,286,124,fill=1,stroke=0);v.setStrokeColor(col('E6EFEE'));v.setLineWidth(.9)
 for y in range(10,121,22):v.line(6,y,280,y)
 for x in range(10,281,22):v.line(x,4,x,119)
 v.setLineWidth(4);v.setStrokeColor(col(teal));p=v.beginPath();p.moveTo(*pts[0])
 for x,y in pts[1:]:p.lineTo(x,y)
 v.drawPath(p)
 for i in [335,680,909]:
  x,y=pts[i];dx,dy=pts[i+12]-pts[i-12];v.saveState();v.translate(x,y);v.rotate(math.degrees(math.atan2(dy,dx)))
  v.setStrokeColor(col(ink));v.setLineWidth(2.7);v.line(-6,-5,1,0);v.line(-6,5,1,0);v.restoreState()
 for i,c in [(0,blue),(-1,teal)]:
  v.setFillColor(col(c));v.setStrokeColor(col(white));v.setLineWidth(2);v.circle(*pts[i],6.6,fill=1)
def path():
 inp=Path('../vio-balanced-slides-20261213/inputs')
 a=np.loadtxt(inp/'winter_balancedpace.txt');z=np.load(inp/'winter.npz')
 from tools.route_map.evaluate import matched,align,sensor
 xyz=sensor(a[:,1:8],z['lever'])
 indices,ref=matched(z['gt'],a[:,0])
 R,_=align(xyz[indices],ref)
 x=np.einsum('ij,jk->ik',xyz,R)[:,:2]
 vec=x[-1]-x[0];vec/=np.linalg.norm(vec)
 xy=np.column_stack([np.einsum('ij,j->i',x,v) for v in [vec,[vec[1],-vec[0]]]])
 assert np.isfinite(xy).all()
 xy-=xy.min(0);xy*=min(253/np.ptp(xy[:,0]),99/np.ptp(xy[:,1]));xy+=([286,124]-np.ptp(xy,0))/2
 np.save('winter-path.npy',xy);print('path',xy[0],xy[-1])
if Path('../vio-balanced-slides-20261213/inputs').exists():path()
art('geometry',286,160,diagram);art('trajectory',286,124,tour)
name='TWIG-VIO-sync'
H=720;W=1280
pdf=canvas.Canvas(name+'.pdf',pagesize=(W,H))
pdf.setTitle('Как TWIG-VIO восстанавливает путь робота')
prs=Presentation();prs.slide_width=Pt(W*.75);prs.slide_height=Pt(H*.75)
slide=prs.slides.add_slide(prs.slide_layouts[6])
def unit(x):return Pt(.75*x)
def pic(f,x,y,w,h):
 pdf.drawImage(f,x,H-y-h,w,h,mask='auto')
 slide.shapes.add_picture(f,unit(x),unit(y),unit(w),unit(h))
def shape(x,y,w,h,fill=white,stroke=edge,r=22,kind=MSO_SHAPE.ROUNDED_RECTANGLE):
 ob=slide.shapes.add_shape(kind,unit(x),unit(y),unit(w),unit(h))
 ob.fill.solid();ob.fill.fore_color.rgb=rgb(fill)
 if stroke:ob.line.color.rgb=rgb(stroke);ob.line.width=unit(1.3)
 else:ob.line.fill.background()
 pdf.setFillColor(col(fill));pdf.setLineWidth(1.3)
 if stroke:pdf.setStrokeColor(col(stroke))
 if kind==MSO_SHAPE.ROUNDED_RECTANGLE:
  ob.adjustments[0]=r/min(w,h);pdf.roundRect(x,H-y-h,w,h,r,fill=1,stroke=int(bool(stroke)))
 elif kind==MSO_SHAPE.OVAL:pdf.circle(x+w/2,H-y-h/2,w/2,fill=1,stroke=0)
 else:
  ob.adjustments[0]=.27;ob.adjustments[1]=.42
  pts=[(0,.365),(.75,.365),(.75,0),(1,.5),(.75,1),(.75,.635),(0,.635)]
  if kind==MSO_SHAPE.DOWN_ARROW:pts=[(v,u)for u,v in pts]
  p=pdf.beginPath()
  for i,(u,v)in enumerate(pts):(p.lineTo if i else p.moveTo)(x+u*w,H-y-v*h)
  p.close();pdf.drawPath(p,fill=1,stroke=0)
 return ob
def txt(x,y,text,size=20,bold=False,c=ink,w=None,lead=None,align='left'):
 font='B' if bold else 'A';lead=lead or 1.22*size
 for i,s in enumerate(text.split('\n')):
  width=fm.stringWidth(s,font,size)
  if w and width>w+.01:print('over',round(width-w),s)
  left=x+((w-width)/2 if align=='center' else 0)
  yy=y+lead*i
  pdf.setFillColor(col(c));pdf.setFont(font,size);pdf.drawString(left,H-yy-size*.91,s)
  ob=slide.shapes.add_textbox(unit(left),unit(yy-size*.04),unit(width+9),unit(size*1.25))
  tf=ob.text_frame;tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
  tf.word_wrap=False;tf.auto_size=None;tf.vertical_anchor=MSO_ANCHOR.TOP
  p=tf.paragraphs[0];p.space_before=p.space_after=0;p.line_spacing=1.
  run=p.add_run();run.text=s;run.font.name='Arial';run.font.size=unit(size);run.font.bold=bold;run.font.color.rgb=rgb(c)
def arrow(x,y):shape(x,y,43,20,teal,None,kind=MSO_SHAPE.RIGHT_ARROW)
pic('back.jpg',0,0,1280,720)
txt(48,34,'Как TWIG-VIO восстанавливает путь робота',39,True)
txt(1070,48,'BALANCED',17,True,teal,160,align='center')
shape(48,95,1184,1.35,edge,None,.6)
txt(48,112,'Глубина задаёт масштаб в метрах. Гироскоп помогает отделить поворот от перемещения.',23,False,ink)
shape(48,170,365,350)
txt(70,187,'Камера и глубина',25,True,blue)
pic('points.jpg',70,229,321,200.625)
shape(71,449,12,12,green,None,kind=MSO_SHAPE.OVAL)
shape(71,480,12,12,rust,None,kind=MSO_SHAPE.OVAL)
txt(94,444,'Больше веса у точек на деревьях',18.5,False,ink,307)
txt(94,475,'Меньше веса у точек на тени',18.5,False,ink)
shape(48,539,365,122)
txt(70,555,'Гироскоп',25,True,blue)
txt(70,593,'Измеряет скорость поворота\nмежду кадрами.',20.5,False,ink,320)
arrow(422,320);arrow(422,590)
shape(474,170,354,491,light,'A4CAC2')
txt(500,187,'Совместная оценка',25,True,teal,305)
pic('geometry.png',505,231,286,160)
txt(500,408,'Ищем движение, которое\nобъясняет сдвиг точек\nи показания гироскопа.',22,True,ink,306,28)
shape(500,509,300,1.3,'A7CAC2',None,.5)
txt(500,531,'Вместе уточняем положение\nи поворот робота, глубины\nточек и смещение нуля\nгироскопа.',20.5,False,ink,307,26)
arrow(837,268)
shape(889,170,343,213)
txt(910,187,'Уточнение пути',25,True,blue)
txt(910,229,'На трёх кадрах сверяем\nдлину шагов и повороты.',21,False,ink,302,26)
txt(910,300,'По акселерометру\nуточняем наклон робота.',21,False,ink,302,26)
shape(1049,390,22,31,teal,None,kind=MSO_SHAPE.DOWN_ARROW)
shape(889,428,343,233)
txt(910,445,'Траектория робота',25,True,teal)
pic('trajectory.png',915,490,286,124)
txt(912,620,'FoMo зимой  ·  вид сверху',17.5,False,grey,299,align='center')
txt(48,681,'SuperPoint находит точки, CoTracker3 следит за ними в следующих кадрах.',17,False,grey)
txt(969,681,'FoMo    /    кадры 723 и 724',16,False,grey)
notes=Path('speech.txt').read_text().strip()
slide.notes_slide.notes_text_frame.text=notes+'\n\nЕсли спросят\n\n'+Path('questions.txt').read_text()
prs.core_properties.title='Как TWIG-VIO восстанавливает путь робота'
prs.save(name+'.pptx');pdf.showPage();pdf.save()
doc=fitz.open(name+'.pdf')
doc[0].get_pixmap(matrix=fitz.Matrix(1.5,1.5)).save(name+'.png')
doc[0].get_pixmap(matrix=fitz.Matrix(.85,.85)).save('preview.png')
assert len(Presentation(name+'.pptx').slides)==1
with ZipFile(name+'.pptx')as z:
 assert z.testzip() is None
 for n in z.namelist():
  if n.endswith('xml'):ET.fromstring(z.read(n))
cw=640;ch=905
c=canvas.Canvas('TWIG-VIO-talk.pdf',pagesize=(cw,ch))
c.setTitle('TWIG-VIO — короткий рассказ и ответы на вопросы')
def prose(s,top,font='A',size=14,step=19,color=ink):
 c.setFont(font,size);c.setFillColor(col(color))
 for ln in simpleSplit(s,font,size,cw-84):
  c.drawString(42,ch-top-size,ln);top+=step
 return top
def header(title,page):
 prose('TWIG-VIO     /     BALANCED',30,'B',12,16,teal)
 c.setStrokeColor(col(edge));c.line(42,ch-55,cw-42,ch-55)
 prose(title,68,'B',26,30)
 c.setFont('A',11);c.setFillColor(col(grey));c.drawString(42,25,'Визуально-инерциальная одометрия     /     VIO Bench');c.drawRightString(cw-42,25,page+'   /   2')
header('Как рассказать за минуту','1')
c.drawImage(name+'.png',42,ch-432,556,312.75)
top=451
for para in notes.split('\n\n')[1:]:top=prose(para,top)+12
print('end 1',top);assert top<885
c.showPage();header('Если спросят о деталях','2')
top=122
lst=Path('questions.txt').read_text().strip().splitlines()
for a,b in zip(lst[::2],lst[1::2]):
 top=prose(a,top,'B',16,21,teal)+5;top=prose(b,top,'A',13.5,18.5)+16
print('end 2',top);assert top<885
c.save()
p=fitz.open('TWIG-VIO-talk.pdf')
for k,page in enumerate(p):page.get_pixmap(matrix=fitz.Matrix(.72,.72)).save('qa%d.png'%k)
