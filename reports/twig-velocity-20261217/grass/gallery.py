import os,zipfile,io,json,numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import matplotlib.patheffects as effects
from matplotlib.ticker import MultipleLocator
from PIL import Image
frames=zipfile.ZipFile('frames.zip')
runs=zipfile.ZipFile('../gpu/runs.zip')
def files(ds):
 return sorted([f for f in frames.namelist() if f.startswith(ds+'/')],key=lambda p:int(p.split('/')[1].split('-')[0]))
def image(f):
 return np.asarray(Image.open(io.BytesIO(frames.read(f))))
def idx(f):return int(f.split('/')[1].split('-')[0])
def contact():
 fig,axes=plt.subplots(6,6,figsize=(15,12))
 for ax,f in zip(axes.flat,files('Grass01')+files('Grass02')):
    ax.imshow(image(f),cmap='gray',vmin=0,vmax=255)
    ax.set_title(f.split('/')[0]+' '+str(idx(f)),size=9,pad=2)
    ax.axis('off')
 fig.tight_layout(pad=.4)
 fig.savefig('contact.jpg',dpi=92)
navy='#16354B';blue='#196696';teal='#087d75';gold='#AD5A27';grey='#526B7C';grid='#DFE8ED'
def txt(x,y,text,size=12,color=navy,bold=False,ha='left'):
 return fig.text(x,y,text,va='top',ha=ha,fontsize=size,color=color,weight='bold' if bold else 'normal')
def plot(ds,n,chosen):
 global fig
 z=np.load(io.BytesIO(runs.read('extra/'+n+'/'+n+'.npz')))
 t=z['times_ns']/1e9;gt=z['gt'];xy=gt[:,1:3]
 fig=plt.figure(figsize=(16,9.3),facecolor='white')
 txt(.038,.952,ds,27,navy,True)
 j='01' if n=='grass1' else '02'
 txt(.961,.94,'M3DGR     /     RGB-D     /     '+j,12,blue,True,'right')
 txt(.039,.874,('Заезд по дорожкам и газону с разворотом в конце.' if j=='01' else 'Петля у водоёма с возвращением к старту.')+'    '+('4 мин 48 с     ·     2 876 кадров' if j=='01' else '2 мин 53 с     ·     1 728 кадров')+'     ·     640 × 480',13,grey)
 ax=fig.add_axes([.055,.165,.208,.583])
 ax.set_aspect('equal',adjustable='box')
 ax.set_axisbelow(True);ax.grid(color=grid,lw=1)
 for spine in ax.spines.values():spine.set_visible(False)
 ax.tick_params(length=0,pad=5,labelsize=10,colors=grey)
 ax.set_xlabel('X, м',color=grey);ax.set_ylabel('Y, м',color=grey)
 for axis in (ax.xaxis,ax.yaxis):axis.set_major_locator(MultipleLocator(20 if j=='01' else 10))
 ax.plot(*xy.T,color=teal,lw=2.3,zorder=2)
 ax.margins(.18,.08)
 ax.scatter(*xy[0],s=88,c=navy,marker='s',edgecolors='white',linewidth=1,zorder=3)
 ax.scatter(*xy[-1],s=90,c=gold,marker='D',edgecolors='white',linewidth=1,zorder=3)
 txt(.154,.815,'Эталонная траектория',13,teal,True,'center')
 txt(.068,.102,'■  Старт',11,navy,True);txt(.168,.102,'◆  Финиш',11,gold,True)
 used=[f for f in files(ds) if idx(f) in chosen];assert len(used)==6
 for i,f in enumerate(used):
    k=idx(f);tm=t[k]
    assert int(Path(f).stem.split('-')[1])==z['times_ns'][k]
    x,y=[np.interp(tm,gt[:,0],gt[:,j]) for j in (1,2)]
    shift={(1,0):(-15,8),(2,0):(21,-4)}.get((int(j),i),(0,0))
    ax.annotate(str(i+1),(x,y),xytext=shift,textcoords='offset points',ha='center',va='center',color='white',size=11,weight='bold',bbox=dict(boxstyle='circle,pad=.34',fc=blue,ec='white',lw=1.2),arrowprops=dict(arrowstyle='-',color=blue,lw=1.3),zorder=5)
    a=.289+(i%3)*.228;top=.816-(i//3)*.376
    fr=fig.add_axes([a,top-.277,.215,.277])
    fr.imshow(image(f));fr.axis('off')
    u=int(round(tm-t[0]))
    txt(a+.002,top-.289,str(i+1)+'     '+f'{u//60:02d}:{u%60:02d}',12,blue,True)
    txt(a+.212,top-.29,'кадр '+str(k),11,grey,False,'right')
 txt(.038,.045,'Номера на траектории соответствуют кадрам справа. Время отсчитано от первого кадра прогона TWIG. Позиции интерполированы по меткам времени.',10,grey)
 fig.savefig(ds+'.jpg',dpi=112,pil_kwargs=dict(quality=94))
 pdf.savefig(fig);plt.close(fig)
if __name__=='__main__':
 with PdfPages('Grass01-Grass02.pdf',metadata={'Title':'M3DGR · Grass01 и Grass02'}) as pdf:
    plot('Grass01','grass1',[127,450,1085,1791,2011,2522])
    plot('Grass02','grass2',[76,247,422,685,919,1312])
