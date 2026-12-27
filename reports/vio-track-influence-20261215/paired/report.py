"""Generate the Russian report and vector figures from audited results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

d=Path(__file__).parent
def read(name):return json.loads((d/name).read_text())
tr=read('trajectory.json')
M={(row['ds'],row['variant']):row for row in tr['records']}
cpu=read('cpu.json')
auc=read('combined.json')['3']
cases=['winter','summer','m3ed','rosario','garden','park']
labels=['FoMo · зима','FoMo · лето','M3ED','Rosario','ROVER · Garden','ROVER · Park']
names=dict(l2='Квадратичная',student='Student-t',ct3='CT3',spread='Разброс',groups='Группы',full='TWIG')
navy='#183449';blue='#196696';sky='#76b5d3';red='#b04d30';gold='#bd802a';muted='#536a78';light='#deeaef';teal='#087d75'
cols=dict(l2='#adbac3',student=muted,ct3=gold,spread=sky,groups=teal,full=blue)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelcolor':muted,'text.color':navy,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'ytick.color':muted,'xtick.color':muted,
                     'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42,'axes.titleweight':'bold'})
def fmt(v,n=3):return f'{v:.{n}f}'.replace('.',',')
def get(ds,m,k='ape_m'):return M[ds,m][k]
def txt(x,y,s,size=13,c=navy,bold=False,ha='left'):
    return fig.text(x,y,s,ha=ha,va='top',fontsize=size,color=c,fontweight='bold' if bold else 'normal',linespacing=1.38)
def page(num,section,title,sub):
    global fig
    fig=plt.figure(figsize=(13,8.2),facecolor='white')
    txt(.054,.952,'TWIG-VIO     /     '+section.upper(),10,blue,True)
    txt(.946,.952,'15.12.2026     /     '+str(num).zfill(2),10,muted,False,'right')
    txt(.054,.895,title,24,navy,True)
    txt(.055,.823,sub,13,muted)
def end(name,note):
    fig.add_artist(Line2D([.055,.946],[.092,.092],transform=fig.transFigure,lw=1,color=light))
    txt(.055,.072,note,10,muted)
    fig.savefig(d/(name+'.svg'))
    pdf.savefig(fig)
    plt.close(fig)
def block(x,y,head,body):
    txt(x,y,head,14,blue,True)
    txt(x,y-.05,body,12.3)
def bars(ax,keys,values,colors,n=3):
    y=np.arange(len(keys))
    ax.barh(y,values,color=colors,height=.58)
    ax.set_yticks(y,keys)
    if not values:return
    mx=max(values)
    ax.set_xlim(0,mx*1.35)
    ax.invert_yaxis()
    ax.set_xticks([])
    for j,val in enumerate(values):
        ax.text(val+.025*mx,j,fmt(val,n),ha='left',va='center',color=navy,fontsize=11)
def chart(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=light)
    ax.tick_params(pad=6)
with PdfPages(d/'twig-track-study.pdf',metadata={'Title':'TWIG-VIO. Как надёжность треков влияет на траекторию'}) as pdf:
    page(1,'Основной результат','Что спасает траекторию на зимнем FoMo',
         'На снегу тень автомобиля движется вместе с камерой. Точки внутри тени создают иллюзию остановки.')
    ax=fig.add_axes([.055,.342,.413,.423])
    ax.imshow(plt.imread(d/'winter-frame.png'),cmap='gray',vmin=0,vmax=1)
    ax.set_axis_off()
    txt(.055,.315,'Кадр из зимнего FoMo, 81,9 с',12,muted)
    ax=fig.add_axes([.545,.355,.39,.362]);chart(ax)
    z=np.load(d/'winter-plot.npz')
    for key,label,c,ls in [('GT','Эталон',navy,'--'),('full','TWIG',teal,'-'),('spread','Без групп движения',red,'-')]:
        ax.plot(z['time'],z[key],label=label,c=c,lw=2.7,ls=ls)
    ax.set_ylim(-.3,14.4);ax.set_xlim(80,87)
    ax.set_xlabel('Время от начала записи, с');ax.set_ylabel('Перемещение от отметки 80 с, м')
    ax.legend(loc='upper left',frameon=False,fontsize=10)
    txt(.055,.225,'За семь секунд машина сместилась на 13,33 м',16,navy,True)
    txt(.055,.168,'Без разделения движений TWIG восстановил 0,51 м. С разделением — 12,92 м. На всей записи APE снизилась с 21,59 до 0,84 м.',11.7)
    end('01-winter','Перемещение измеряется между двумя положениями антенны. Обе версии используют разброс предсказаний. Длительность записи — 120 с.')

    page(2,'Сравнение на шести записях','Ошибка положения на всей записи',
         'APE в метрах после жёсткого совмещения с эталоном. Меньше — лучше. У каждой записи своя шкала от нуля.')
    for j,(case,label) in enumerate(zip(cases,labels)):
        left=.121+(j%3)*.307
        top=.762-(j//3)*.32
        txt(left-.066,top,label,14,navy,True)
        ax=fig.add_axes([left,top-.276,.22,.22])
        keys=[m for m in names if (case,m) in M]
        bars(ax,[names[m] for m in keys],[get(case,m) for m in keys],[cols[m] for m in keys])
        ax.tick_params(axis='y',labelsize=9.6)
    end('02-ape','CT3 добавляет к Student-t вес от трекера. TWIG добавляет к Student-t разброс и группы движения. Прочие этапы оценки позы сохранены.')

    page(3,'Проверка вклада','Где учитывается надёжность точки',
         'В каждом прогоне Balanced заново вычисляет точки, треки и стереоглубину. Кадры и параметры гироскопа одинаковы.')
    block(.055,.735,'Разброс повторных предсказаний',
          'Трекер уточняет один и тот же пиксель по мере\nпоступления новых кадров. Если оценки расходятся,\nграф слабее доверяет координате вдоль направления\nэтого разброса.')
    txt(.067,.54,r'$C_i=\sigma_0^2 I+\frac{1}{n_i-1}\sum_j (u_{ij}-\bar u_i)(u_{ij}-\bar u_i)^\top$',17,navy)
    txt(.055,.436,'При одном наблюдении остаётся только шум в 1 пиксель.\nВ граф входит последняя доступная координата.',11.7,muted)
    block(.055,.323,'Принадлежность к группе движения',
          'Из треков и глубины получаем одну или две версии\nпереноса. Точки второй группы слабее влияют на\nрешение. Отдельная поправка уточняет перенос.')
    txt(.57,.735,'Зимний FoMo  /  APE, м',14,navy,True)
    keys=[('spread','Без групп'),('graph','Только граф'),('post','Только поправка'),('full','Оба этапа')]
    keys=[k for k in keys if ('winter',k[0]) in M]
    ax=fig.add_axes([.674,.431,.265,.255])
    bars(ax,[k[1] for k in keys],[get('winter',k[0]) for k in keys],[red,teal,sky,blue][:len(keys)],3)
    txt(.57,.354,'Все четыре варианта сохраняют разброс.\nМеняется только место применения групп.',12,muted)
    txt(.57,.225,'С одной поправкой сдвиг за 7 с почти точен\n(13,36 м). На всей записи веса в графе дали\nменьшую ошибку положения.',11.6)
    end('03-location','Критерий групп использует геометрию точек. Ручная разметка тени и эталонные позы в оптимизацию не входят.')

    page(4,'Качество сигнала','Что лучше выявляет ошибочное наблюдение',
         'На M3ED у 2 333 из 31 255 наблюдений отклонение от эталонной эпиполярной линии превысило 3 пикселя.')
    txt(.055,.728,'Ранжирование по ненадёжности  /  AUC',14,navy,True)
    ax=fig.add_axes([.156,.485,.32,.18])
    bars(ax,['CoTracker3','Разброс'],[auc['ct3'],auc['spread']],[gold,sky])
    txt(.055,.415,'Чем ближе AUC к 1, тем лучше сигнал отделяет\nгеометрически ошибочные наблюдения от остальных.\nСлучайное ранжирование даёт 0,5.',12,muted)
    txt(.055,.25,'Разница AUC в пользу CoTracker3 — 0,042.\nИнтервал по блокам времени от 0,026 до 0,060.',12,navy,True)
    block(.539,.73,'Добавляет ли разброс новую информацию?',
          'Разделили запись на четыре временные части.\nНа трёх обучали простую логистическую модель,\nна оставшейся проверяли её прогноз. Около\nграниц исключали 1,5 с обучающих данных.')
    txt(.539,.485,'0,8781   →   0,8786',24,blue,True)
    txt(.539,.406,'AUC после добавления разброса к confidence CT3.\nИнтервал изменения включает ноль. Устойчивый\nвыигрыш этого сочетания пока не подтверждён.',12)
    txt(.539,.242,'Ошибки вдоль эпиполярной линии могут пройти\nэту проверку. Согласованный сдвиг всей группы\nтакже может иметь малый разброс.',11.7,muted)
    end('04-confidence','Одна запись M3ED, около 24 с. Кэш CoTracker3 с окном 12 кадров, возможная задержка до 10 кадров. В Balanced окно составляет 10 кадров.')

    page(5,'Локальная устойчивость','Когда разброс помогает заметить сдвиг',
         'Один и тот же сдвиг на последнем кадре мог появиться сразу или нарастать при каждом уточнении.')
    ax=fig.add_axes([.225,.29,.331,.39]);chart(ax)
    keys=['transient','drift','persistent','coherent']
    labs=['Последняя оценка','Постепенный сдвиг','Постоянный сдвиг','Одна группа точек']
    for j,k in enumerate(keys):
        v=cpu[k+'_high']['contrasts_mm']['full minus groups']
        lo,hi=v['bootstrap95'];avg=v['mean']
        ax.plot([lo,hi],[j,j],lw=2,c=blue);ax.scatter([avg],[j],s=64,c=teal if avg<0 else red,zorder=3)
    ax.set_yticks(range(4),labs);ax.set_ylim(3.5,-.5)
    ax.axvline(0,color=muted,ls='--',lw=1)
    ax.set_xlabel('С разбросом минус без разброса, мм')
    txt(.055,.757,'Сдвиг 10–20 пикселей у 25–50% точек',14,navy,True)
    txt(.055,.182,'Слева от нуля добавление разброса уменьшает ошибку.',11.5,muted)
    block(.608,.753,'Что меняли',
          'Для 153 пар кадров проверили 80 вариантов\nискажений на пару. Сдвиг от 1 до 20 пикселей\nдобавляли к 5, 10, 25 или 50% наблюдений.\nConfidence CT3 оставался исходным.')
    block(.608,.5,'Что измеряли',
          'Оценивали поворот и перенос по двум кадрам\nс глубиной в начале шага. Усредняли разницу\nпо интервалам, затем поровну по записям.\nПолосы показывают 95% интервалы бутстрэпа\nпо исходным парам внутри каждой записи.')
    txt(.608,.213,'Сильные искажения показаны отдельно.\nРезультаты всей сетки сохранены в архиве.',11.5,muted)
    end('05-local','Общий PnP не дал начальную позу в 104 из 12 240 искажённых случаев. Эти случаи исключены для всех методов. По M3ED всего 6 пар.')

    page(6,'Стресс-тест всей системы','Как ошибка трекера меняет траекторию',
         'После трекинга смещали четверть точек на 10 пикселей. Начальные координаты и видимость сохраняли.')
    for j,case in enumerate(['m3ed','winter']):
        x0=.083+j*.455
        txt(x0,.748,'M3ED' if j==0 else 'FoMo · зима',15,navy,True)
        ax=fig.add_axes([x0,.338,.37,.31]);chart(ax)
        x=np.arange(3)
        for offset,m,legend in [(-.175,'groups','Только группы'),(.175,'full','Группы и разброс')]:
            vals=[get(case,m+k) if (case,m+k) in M else np.nan for k in ('','_intermittent','_persistent')]
            bars_=ax.bar(x+offset,vals,width=.32,color=cols[m],label=legend)
            ax.bar_label(bars_,labels=[fmt(v,2) if np.isfinite(v) else '' for v in vals],padding=4,fontsize=10)
        ax.margins(y=.2)
        ax.set_xticks(x,['Исходные','Смена точек','Те же точки'])
        ax.set_ylabel('APE, м')
        if j==1:ax.legend(ncol=2,loc='lower right',bbox_to_anchor=(1,1.05),frameon=False,fontsize=10)
    txt(.055,.226,'Сдвигали новый набор на каждом вызове трекера или одни и те же точки в течение трека. Внутри каждой пары\nсдвиги совпали. На M3ED разброс увеличил APE в обоих тестах, на зимнем FoMo различия меньше 1 мм.',12)
    end('06-stress','Один фиксированный набор искажений на условие. Это проверка чувствительности к ошибке координат после трекера, без изменения изображений.')

    page(7,'Ресурсы и границы проверки','Скорость обработки на RTX 5060 Ti',
         'В замер входят SuperPoint, CoTracker3, расчёт стереоглубины и оценка позы. Запуски выполнялись по одному.')
    ax=fig.add_axes([.18,.285,.34,.41])
    y=np.arange(6)
    for off,key,c,title in [(-.18,'fps',blue,'TWIG Balanced'),(.18,'required_hz',sky,'Входной поток')]:
        values=[get(ds,'full',key) if (ds,'full') in M else 0 for ds in cases]
        bars_=ax.barh(y+off,values,height=.31,color=c,label=title)
        ax.bar_label(bars_,labels=[fmt(v,1) for v in values],padding=5,fontsize=10)
    ax.set_xlim(0,19);ax.invert_yaxis()
    ax.set_yticks(y,labels);ax.set_xticks([]);ax.legend(loc='lower left',bbox_to_anchor=(-.05,1.01),ncol=2,frameon=False)
    txt(.18,.221,'Кадры в секунду',11,muted)
    block(.566,.741,'Покрытие',
          'M3ED — 993 позы на 1 027 входных кадров.\nПервые 34 кадра отведены на запуск. Из потока\n25 Гц взят каждый третий кадр. Остальные\nзаписи сравниваются в подготовленных границах.')
    block(.566,.501,'Память и задержка',
          'Пик выделенной памяти PyTorch — 720–1 091 МиБ.\nРезерв достигал 1 314 МиБ. Полная память\nпроцесса может быть выше. Для оценки задержки\nнужно также учитывать ожидание окна трекера.')
    block(.566,.287,'Перенос на Scout',
          'Подготовлены чтение записей RGB-D и IMU,\nпроверка входа и перевод позы к корпусу. На\nбортовой RTX 4060 производительность не измеряли.')
    end('07-resources','APE сравнивает положение датчика с уникальными ближайшими отсчётами до 80 мс. Масштаб равен 1. Знак плеча призмы ROVER предварительный.')
