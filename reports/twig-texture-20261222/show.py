from grove import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patches,patheffects as pe
from matplotlib.colors import ListedColormap
import cv2
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
N='#192F46';G='#007363';O='#B44C23';S='#415F79';blue='#2F61A4';lime='#30FDD6';red='#FF8C58'
f=plt.figure(figsize=(10,8))
def text(x,y,s,c=N,size=11,b=False,**kw):
    f.text(x,y,s,ha='left',va='top',color=c,fontsize=size,weight='bold' if b else 'normal',linespacing=1.42,**kw)
def axis(x,y,w,h):return f.add_axes((x,y,w,h))
text(.053,.954,'TWIG-VIO     /     ПРОВЕРКА ТРЕКЕРА KLT                                      MIDDLEBURY   ·   GROVE3',G,10,True)
text(.05,.902,'Почему трек вернулся, но точка потерялась',N,21,True)
z=np.load('inputs/Grove3.npz');i=136;xy=z['xy'][i];gt=z['gt'][i];pred=z['F'][i,5:7]
u,v=xy;flow=z['flow']
src,dst=[cv2.imread('inputs/Grove3'+str(j)+'.png',0)for j in [0,1]]
same=norm(flow[v-8:v+9,u-8:u+9]-flow[v,u])<=1
assert same.sum()==55 and round(norm(pred-gt),2)==5.33
text(.053,.835,'Кадр 1. В центре окна',N,11.5,True)
text(.361,.835,'Движение внутри окна',N,11.5,True)
text(.67,.835,'Кадр 2. Промах 5,33 пикселя',N,11.5,True)
for j,x in enumerate([.053,.361,.67]):
    g=axis(x,.465,.277,.34625)
    g.axis('off')
    if j==1:
        g.imshow(same,cmap=ListedColormap(['#FACDB5',G]),interpolation='nearest')
        for k in np.arange(.5,16):
            g.axhline(k,color='white',lw=.4);g.axvline(k,color='white',lw=.4)
        g.scatter(8,8,marker='+',s=62,color='white',lw=1.5)
    else:
        g.imshow(src if j==0 else dst,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
        center=xy if j==0 else .5*(gt+pred)
        g.set(xlim=(center[0]-19,center[0]+19),ylim=(center[1]+19,center[1]-19))
        if j==0:
            g.add_patch(patches.Rectangle(xy-8.5,17,17,ec='white',fc='none',lw=1.4,path_effects=[pe.withStroke(linewidth=2.7,foreground=N)]))
        for p,col,m in ([(xy,lime,'+')]if j==0 else [(gt,lime,'+'),(pred,red,'x')]):
            g.scatter(*p,marker=m,color=col,s=95,lw=2.2,path_effects=[pe.withStroke(linewidth=4,foreground=N)])
text(.053,.444,'Окно KLT 17 × 17 пикселей.\nОбратная проверка дала\nошибку всего 0,07 пикселя.',S,10)
text(.361,.444,'55 пикселей движутся как центр',G,10,True)
text(.361,.416,'234 отличаются более чем\nна пиксель по эталонному потоку.',O,10)
text(.67,.444,'+   Эталонная позиция',G,10.5,True)
text(.67,.413,'×   Оценка KLT',O,10.5,True)
text(.053,.326,'Доля промахов больше пикселя среди прошедших обратную проверку',N,12.5,True)
text(.053,.286,'Группы по доле пикселей в окне, у которых смещение отличается от центрального больше чем на пиксель.',S,9.3)
rows=list(csv.DictReader(open('mixed.csv')))
g=axis(.225,.102,.64,.15)
for j,(n,col)in enumerate([('Grove2',blue),('Grove3',G)]):
    r=[a for a in rows if a['route']==n and a['group']=='accepted'][1:]
    for k,a in enumerate(r):
        y=k+(j-.5)*.37;v=float(a['risk'])*100
        g.barh(y,v,height=.30,color=col)
        g.text(v+.7,y,('{:.1f}%'.format(v)).replace('.',',')+'  ('+a['bad']+'/'+a['N']+')',va='center',color=col,size=9,weight='bold')
g.set(yticks=[0,1,2],yticklabels=['Менее 10%','От 10 до <30%','30% и более'],ylim=(2.55,-.55),xlim=(0,53),xticks=[])
for s in g.spines:g.spines[s].set_visible(False)
g.tick_params(length=0,labelcolor=N)
text(.053,.072,'■  Grove2',blue,10,True);text(.19,.072,'■  Grove3',G,10,True)
text(.34,.072,'Эталонный поток доступен для анализа. У робота такого измерения нет.',S,9.5)
f.savefig('TWIG-window.pdf',dpi=180)
f.savefig('TWIG-window.png',dpi=130)
