warm=[f'warm{i:02d}Cal' for i in [0,1,2,9,10,19,20] if (f'warm{i:02d}Cal',h) in A]
if warm:
 page(14,'Чувствительность к старту','Как влияет число кадров до первой оценки','Сокращаем только разогрев. Во всех запусках те же 993 момента оценки, тот же IMU и одна поправка +1,5 пикселя.')
 legend(.055,.724,[('Balanced',muted),('Один граф',blue),('Два графа',teal)],.15)
 ax=chart(.095,.315,.58,.332)
 for i,(mode,color) in enumerate([(b,muted),(g,blue),(h,teal)]):
  z=[val(ds,mode) for ds in warm]
  ax.bar(np.arange(len(z))+(i-1)*.245,z,width=.227,color=color)
 ax.set_xticks(np.arange(len(warm)),[34-int(k[4:6]) for k in warm])
 ax.set_ylim(0,1.14*max(val(ds,mode) for ds in warm for mode in [b,g,h]))
 ax.set_ylabel('APE, м');ax.set_xlabel('Кадры разогрева')
 gains=np.array([100*(1-val(ds,h)/val(ds,b)) for ds in warm])
 txt(.722,.662,str(int((gains>0).sum()))+' из '+str(len(gains)),28,teal,True)
 txt(.722,.579,'запусков с меньшей APE\nу двух графов',11.3)
 txt(.722,.457,'Диапазон снижения APE',11.3,muted)
 txt(.722,.402,fmt(gains.min(),1)+'…'+fmt(gains.max(),1)+'%',18,navy,True)
 txt(.055,.192,'Без явной поправки стерео пересборка того же потока дала 52,55 м у Balanced. После возврата поправки — 2,09 м.',11.4)
 end('14-warmup','Начала перекрываются. Проверка оценивает зависимость от разогрева на одной траектории, перенос на новые маршруты оценивается отдельно.')
if ('m3edRolling',h) in A:
 page(15,'Проверка масштаба','Можно ли вычислить поправку из самой записи?','Используем прошлые треки, гироскоп и диспаратность. Расписание рассчитано заранее и проверено вторым проходом.')
 txt(.055,.731,'Оценённая поправка, пиксели',13,navy,True)
 legend(.055,.67,[('Tree Tunnel',blue),('Sand',teal),('Ponds',gold)],.139)
 z=get('offsets')
 ax=chart(.091,.33,.365,.27)
 for ds,c in zip(M,[blue,teal,gold]):
  tab=[v for v in z if v['ds']==ds]
  ax.plot([int(v['stamp_ns'])*1.e-9 for v in tab],[float(v['px']) for v in tab],lw=1.6,color=c)
 ax.set_ylim(.3,1.9);ax.set_xlabel('Время, с')
 txt(.055,.207,'Медиана за 30 с с задержкой в 1 с. Пока собрано\nменьше 30 оценок, используем прежние +1,5 пикселя.',10.8)
 txt(.527,.731,'Balanced  ·  APE, м  ↓',13,navy,True)
 legend(.527,.67,[('Фиксированная',muted),('Из истории',teal)],.189)
 multi([.56,.33,.384,.268],N,[[val(ds,b) for ds in seq] for seq in [['m3ed','sandCal','pondsCal'],[k+'Rolling' for k in M]]],[muted,teal],2,None,10.05)
 txt(.528,.215,'Для полевого применения предстоит проверить\nточность и задержку оценки за один проход.',11.3)
 end('15-offset','Оценка поправки не использует эталон. Это поисковая проверка после просмотра ошибок. Время подготовки расписания не входит в FPS.')
