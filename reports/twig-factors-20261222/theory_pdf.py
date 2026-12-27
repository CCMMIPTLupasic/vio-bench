"""Vector typesetting of THEORY.md using Matplotlib's mathtext."""
import re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from functools import lru_cache
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'mathtext.fontset':'dejavusans','mathtext.default':'it'})
N='#142D42';G='#007565';O='#B44C23';S='#50677B';B='#285C9D'
W,H=641,864
LEFT=43
WIDTH=W-2*LEFT-4
dummy=plt.figure(figsize=(W/72,H/72),dpi=72)
ren=dummy.canvas.get_renderer()
@lru_cache(maxsize=50000)
def size(s,pt,b=False):
    f=FontProperties(family='DejaVu Sans',size=pt,weight='bold' if b else 'normal')
    return ren.get_text_width_height_descent(s,f,'$'in s)
def clean(s):
    return s.replace(r'\mathcal L',r'\mathcal{L}').replace(r'\text{',r'\mathrm{').replace(r'\operatorname{Cov}',r'\mathrm{Cov}').replace(r'\operatorname{Var}',r'\mathrm{Var}').replace(r'\varepsilon',r'\epsilon')
def wrap(s,pt,width=WIDTH,b=False):
    tokens=re.findall(r'(?:\$[^$]*\$|[^\s$])+',s)
    lines=[];line=''
    for token in tokens:
        z=(line+' '+token).strip()
        if size(z,pt,b)[0]>width and line:
            lines.append(line);line=token
        else:line=z
    if line:lines.append(line)
    return lines
def layout(section,pt):
    y=58;frags=[]
    def line(s,x,sz,c=N,b=False,url=None,space=1.42):
        nonlocal y
        w,h,d=size(s,sz,b)
        assert w<=W-x-LEFT+1,(s,w)
        frags.append((s,x,y,sz,c,b,url))
        y+=max(sz*space,h+.35*sz)
    for s in section:
        s=clean(s)
        if s.startswith('## '):
            for row in wrap(s[3:],18,WIDTH,True):line(row,LEFT,18,N,True,space=1.28)
            y+=16
        elif s.startswith('### '):
            for row in wrap(s[4:],pt*1.14,WIDTH,True):line(row,LEFT,pt*1.14,G,True,space=1.28)
            y+=8
        elif s.startswith('$$'):
            m='$'+s[2:-2].strip()+'$'
            sz=pt*1.21
            while size(m,sz)[0]>WIDTH-20:sz-=.2
            y+=3
            line(m,LEFT+10,sz,B,space=1.45)
            y+=9
        elif s.startswith('- ['):
            x=re.match(r'- \[([^\]]+)\]\(([^)]+)\)(.*)',s)
            label,url,descr=x.groups()
            for row in wrap(label,pt,WIDTH,True):line(row,LEFT,pt,B,True,url)
            descr=descr.strip().lstrip('— ')
            if '['in descr:
                z=re.search(r'\[(.*?)\]\((.*?)\)',descr);url=z[2];descr=descr.replace(z[0],z[1])
            for row in wrap(descr,pt*.94):line(row,LEFT,pt*.94,S,url=url)
            y+=10
        else:
            enum=re.match(r'^(\d+)\. \*\*(.*?)\*\* (.*)',s)
            if enum:
                num,title,s=enum.groups()
                for row in wrap(num+'    '+title.rstrip('.'),pt*1.03,WIDTH,True):line(row,LEFT,pt*1.03,G,True)
            s=s.replace('**','').replace('- ','• ',1)if s.startswith('- ')else s
            for row in wrap(s,pt):line(row,LEFT,pt)
            y+=pt*.73
    return y,frags
def groups():
    content=Path('THEORY.md').read_text().splitlines()
    sections=[]
    for s in content[4:]:
        if not s:continue
        if s.startswith('## '):sections.append([])
        if s.startswith('### Почему исчезающая'):
            sections.append(['## 9.2. Как шум шага меняет оценку масштаба']);continue
        sections[-1].append(s)
    sections[0].insert(1,content[2])
    sections[8][0]='## 9.1. Как ошибка шага попадает в положение'
    return sections
def show(fig,s,x,y,sz,c=N,b=False,url=None):
    fig.text(x/W,1-y/H,s,fontsize=sz,color=c,fontweight='bold'if b else 'normal',ha='left',va='top',url=url)
with PdfPages('TWIG-theory.pdf',metadata={'Title':'Модель ошибок TWIG-VIO. Уравнения и гипотезы'})as pdf:
    sections=groups()
    for i,sec in enumerate(sections):
        pt=12.4
        while True:
            end,items=layout(sec,pt)
            if end<H-50:break
            pt=round(pt-.2,2)
            if pt<8.8:raise ValueError((i,pt,end))
        fig=plt.figure(figsize=(W/72,H/72),dpi=72)
        show(fig,'TWIG-VIO     /     МОДЕЛЬ ОШИБОК',LEFT,26,9.5,G,True)
        show(fig,'22.12.2026',W-99,26,9.5,S)
        for args in items:show(fig,*args)
        show(fig,'Факторы, связи и наблюдаемость     /     Математическое приложение',LEFT,H-33,9,S)
        show(fig,f'{i+1:02}   /   {len(sections)}',W-88,H-33,9,S)
        fig.canvas.draw()
        boxes=[x.get_window_extent().transformed(fig.transFigure.inverted())for x in fig.texts]
        for j,box in enumerate(boxes):
            assert box.x1<.962 and box.y0>.009,(i,j,box)
            for k,other in enumerate(boxes[:j]):
                if min(box.x1,other.x1)-max(box.x0,other.x0)>.001:
                    assert min(box.y1,other.y1)-max(box.y0,other.y0)<.003,(i,j,k,box,other)
        pdf.savefig(fig);plt.close(fig)
        print(i+1,pt,round(end),len(items))
plt.close(dummy)
