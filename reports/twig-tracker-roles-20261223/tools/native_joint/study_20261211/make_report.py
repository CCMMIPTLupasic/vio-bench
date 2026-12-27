"""Standalone white-background report and source plots from frozen local artifacts."""
import argparse,json,sys,hashlib,shutil,textwrap
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
p=argparse.ArgumentParser();p.add_argument('--snapshot',required=True);p.add_argument('--evaluation',required=True);p.add_argument('--reference-snapshot',required=True);p.add_argument('--repo',required=True);p.add_argument('--out',required=True);p.add_argument('--scale-compatibility');a=p.parse_args();sys.path.insert(0,a.repo)
from tools.native_joint.evaluation import sensor_positions
s=Path(a.snapshot);e=Path(a.evaluation);ref=Path(a.reference_snapshot);out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
rows=json.loads((e/'results.json').read_text())['rows'];by={r['case']:r for r in rows};cases=['m3ed','winter','summer','rosario','garden','park'];labels={'m3ed':'M3ED','winter':'FoMo · зима','summer':'FoMo · лето','rosario':'Rosario','garden':'ROVER · Garden','park':'ROVER · Park'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','axes.grid':True,'grid.alpha':.2,'figure.facecolor':'white','savefig.facecolor':'white'})
ink='#20313c';accent='#ab4f39';blue='#3276ae';green='#39795b'
def page(title,subtitle=None):
 f=plt.figure(figsize=(16,9));f.text(.045,.94,title,fontsize=29,fontweight='bold',color=accent,va='top')
 if subtitle:f.text(.045,.875,subtitle,fontsize=13,color=ink,va='top')
 return f

def save(pdf,f,name):
 f.savefig(out/(name+'.png'),dpi=130);pdf.savefig(f);plt.close(f)

def text(f,y,value,size=19):f.text(.055,y,value,ha='left',va='top',fontsize=size,color=ink,linespacing=1.5)
def fullkey(case):
 if case=='park' and by.get('park-budgeted',{}).get('status')=='evaluated':return 'park-budgeted'
 return 'm3ed-restored-full' if case=='m3ed' and by.get('m3ed-restored-full',{}).get('status')=='evaluated' else case+'-full'

def num(x,d=4):return '—' if x is None else ('%.*f'%(d,x)).replace('.',',')
def metric_table(f,bbox,headers,values,widths):
 ax=f.add_axes(bbox);ax.axis('off');t=ax.table(cellText=values,colLabels=headers,cellLoc='left',colLoc='left',loc='upper left',colWidths=widths);t.auto_set_font_size(False);t.set_fontsize(12);t.scale(1,1.9)
 for (r,c),cell in t.get_celld().items():
  cell.set_linewidth(.5);cell.set_edgecolor('#d4dadd');cell.set_text_props(color=ink,ha='left')
  if r==0:cell.set_facecolor('#f0f3f5');cell.set_text_props(weight='bold')
 return t

with PdfPages(out/'vio-native-joint-20261211.pdf',metadata={'Title':'VIO Bench · совместная оптимизация поз, глубины и gyro bias','Author':'Андрей Останин'}) as pdf:
 f=page('Совместная оценка поз, глубины и gyro bias','VIO Bench · один native метод · 11 декабря 2026')
 text(f,.79,'SuperPoint → CoTracker3 → исходные visual/depth факторы LEAP',22)
 text(f,.70,'В ту же задачу добавлены SO(3)-факторы от raw гироскопа и 3D bias.',20)
 text(f,.60,r'$\min_{T,\rho,b_g}\;E_{visual/depth}(T,\rho)+E_{gyro}(T,b_g)+E_{prior}(b_g)$',26)
 text(f,.48,'Первые 7 с: visual. Далее позы и bias получают общий шаг;\nобратные глубины обновляются из той же Schur-системы.',20)
 text(f,.33,'Bias постоянен внутри текущего окна. Начальный prior распространяется\nпо заданному random walk; прошлый posterior повторно не используется.',18)
 text(f,.19,'Без акселерометра, velocity/gravity состояний и полной маргинализации.\nЭто рабочая совместная постановка; улучшение APE проверяется отдельно.',17)
 text(f,.08,'Масштаб задаётся метрической глубиной; гироскоп ограничивает вращение.',16)
 save(pdf,f,'01-method')
 f=page('Данные проверки','Реальные кадры подготовленных записей. SP/CT3: свежий прогон; восстановленный M3ED — исходный кэш.')
 descriptions={'m3ed':'tree_tunnel · камеры stride3, IMU, GT позы','winter':'зимний интервал ~120 с · стерео, IMU, GT','summer':'летний интервал ~120 с · стерео, IMU, GT','rosario':'sequence03 · камеры stride3, IMU, GNSS','garden':'сад · камеры stride3, IMU, тахеометр','park':'парк · камеры stride3, IMU, тахеометр'}
 for index,case in enumerate(cases):
  row,col=divmod(index,3);x=.05+col*.32;image_path=next((ref/'images').glob(case+'-*.png'));pixels=plt.imread(image_path);width=.22;height=width*16/9*pixels.shape[0]/pixels.shape[1];top=.78 if row==0 else .385
  ax=f.add_axes([x,top-height,width,height]);ax.axis('off');ax.imshow(pixels,cmap='gray');ax.set_anchor('NW')
  caption=.514 if row==0 else .075
  f.text(x,caption,labels[case],fontsize=15,fontweight='bold',color=ink,va='top');f.text(x,caption-.035,descriptions[case],fontsize=10,color=ink,va='top')
 f.text(.05,.835,'TerraSentia: joint gyro не запускался — camera–IMU extrinsics пока не проверены.',fontsize=11,color=ink)
 save(pdf,f,'02-data')
 f=page('Точность одного совместного метода','APE положения, SE(3), масштаб 1. Короткие прогоны — общий пресет; M3ED full — восстановленный live_late.')
 values=[]
 for case in cases:
  r=by.get(case,{})
  if r.get('status')=='evaluated':values.append([labels[case]+(' *' if case in ['garden','park'] else ''),str(r['frames']),num(r['clip_s'],1),num(r['visual_APE_m']),num(r['joint_APE_m']),('%+.2f%%'%r['change_pct']).replace('.',',')])
  else:values.append([labels[case],r.get('status','не запускался'),'—','—','—','—'])
 metric_table(f,[.04,.47,.91,.33],['Фрагмент','Кадры','Секунды','Visual, м','Joint, м','Изменение'],values,[.23,.10,.12,.17,.17,.18])
 full=[]
 for case in cases:
  r=by.get(fullkey(case),{})
  if r.get('status')=='evaluated':full.append([labels[case]+(' †' if fullkey(case)=='park-budgeted' else ''),str(r['frames']),num(r['clip_s'],1),num(r['joint_APE_m']),str(r['accepted_steps'])])
  else:full.append([labels[case],r.get('status','не запускался'),'—','—','—'])
 f.text(.055,.43,'Длинные прогоны подготовленных записей · тот же метод',fontsize=17,fontweight='bold',color=ink)
 metric_table(f,[.04,.105,.91,.29],['Запись','Кадры / статус','Секунды','Joint APE, м','Принято шагов'],full,[.23,.20,.14,.19,.24])
 f.text(.055,.055,'* ROVER: знак прежнего lever arm не проверен; абсолютные APE предварительны. Park-фрагмент почти неподвижен.',fontsize=10,color=ink)
 f.text(.055,.025,'† Park: длинный префикс выбран по оставшемуся времени, без GT. Полный visual-контроль есть только для восстановленного M3ED.',fontsize=10,color=ink)
 save(pdf,f,'03-metrics')
 if a.scale_compatibility and by.get('m3ed-restored-full',{}).get('status')=='evaluated':
  raw=by['m3ed-restored-full'];compat=json.loads((Path(a.scale_compatibility)/'evaluation.json').read_text())['primary']['variants'];cv=compat['visual']['ape_rmse_m'];cj=compat['joint']['ape_rmse_m']
  f=page('M3ED: восстановлена исходная визуальная основа','Вся длительность tree_tunnel (~123 с), камеры: каждый третий кадр — 1027 из 3080; 993 позы с 4,08 с.')
  text(f,.78,'''Сохранены controlled LEAP, калиброванная глубина, late-политика
и исходные SP/CT3 треки. Все 25 поз до включения gyro совпали точно.''',18)
  metric_table(f,[.04,.43,.91,.19],['Выходная стадия','Visual APE, м','Joint APE, м','Изменение'],[
   ['Исходный выход',num(raw['visual_APE_m']),num(raw['joint_APE_m']),('%+.2f%%'%raw['change_pct']).replace('.',',')],
   ['Прежний масштабный этап',num(cv),num(cj),('%+.2f%%'%(100*(cj/cv-1))).replace('.',',')]], [.36,.22,.22,.20])
  text(f,.36,'''Gain — прежние причинные поправки масштаба от original visual.
Это условное сравнение с фиксированным внешним этапом:
новый joint-оптимизатор самостоятельно эти gain не оценивал.''',17)
  text(f,.20,'''Ранее приведённые 2,66 м относились к этому масштабному этапу.
Общий пресет дал 47,34 м и не заменяет проверенную основу M3ED.
Нового выигрыша от совместной оценки bias здесь пока нет.''',17)
  save(pdf,f,'04-m3ed')
 f=page('Оценённый bias во времени','Показан полный успешный прогон, если он завершён; иначе — проверенный фрагмент. Это оценка модели, не GT bias.')
 for idx,case in enumerate(cases):
  key=fullkey(case) if by.get(fullkey(case),{}).get('status')=='evaluated' else case
  ax=f.add_subplot(2,3,idx+1)
  if by.get(key,{}).get('status')!='evaluated':ax.axis('off');continue
  records=[json.loads(line) for line in (s/'runs'/key/'vo/gyro_bias_ba_iterations.jsonl').read_text().splitlines() if line];unique={r['time_s']:r for r in records};records=list(unique.values());tr=np.loadtxt(s/'runs'/key/'vo'/by[key].get('trajectory_file','traj_tum.txt'),ndmin=2);cfg=json.loads((s/'configs'/('m3ed-restored.json' if key=='m3ed-restored-full' else case+'.json')).read_text());origin=cfg['bias_available_after_s']-7.;t=np.array([r['time_s']-origin for r in records]);bias=np.rad2deg(np.array([r['latest_bias'] for r in records]))
  for j,label in enumerate(['x','y','z']):ax.plot(t,bias[:,j],label=label,lw=1.3)
  ax.axvline(7,color='black',linestyle=':',lw=.8);ax.set_title(labels[case]+(' · полная' if key.endswith('-full') else ' · фрагмент'),fontsize=12);ax.set_xlabel('Время, с');ax.set_ylabel('Bias, °/с');ax.legend(ncol=3,fontsize=8)
 f.subplots_adjust(left=.07,right=.97,bottom=.09,top=.77,hspace=.48,wspace=.31)
 save(pdf,f,'05-bias')
 f=page('Траектории длинных прогонов','GT и joint; сопоставимый полный visual добавлен для M3ED. Одно SE(3) на траекторию, масштаб не подгоняется.')
 for idx,case in enumerate(cases):
  ax=f.add_subplot(2,3,idx+1)
  key=fullkey(case)
  if by.get(key,{}).get('status')!='evaluated':ax.axis('off');continue
  m=json.loads((e/(key+'.json')).read_text());lever=m['lever_in_output_frame_m'];gtpath=ref/'references'/case/('reference/gt.txt' if case in ['winter','summer'] else 'gt_tum.txt');gt=np.loadtxt(gtpath,ndmin=2);times=np.array(m['primary']['common_GT_timestamps_s']);truth=gt[np.searchsorted(gt[:,0],times),1:4];origin=truth[0]
  ax.plot(truth[:,0]-origin[0],truth[:,1]-origin[1],color='black',label='GT',lw=1.5)
  for label in ['visual','joint']:
   if label not in m['trajectory_sources']:continue
   source=m['trajectory_sources'][label];path=(s if source['root']=='snapshot' else ref)/source['path'];color=blue if label=='visual' else accent
   tr=np.loadtxt(path,ndmin=2);positions=sensor_positions(tr,lever)[:,1:4];transform=m['primary']['variants'][label];aligned=np.einsum('ni,ji->nj',positions,np.asarray(transform['rotation']))+transform['translation_m']-origin
   ax.plot(aligned[:,0],aligned[:,1],color=color,label=label,lw=1.1)
  ax.set_title(labels[case]+(' *' if case in ['garden','park'] else ''),fontsize=12);ax.set_xlabel('GT X, м');ax.set_ylabel('GT Y, м');ax.set_aspect('equal',adjustable='datalim');ax.legend(fontsize=8)
 f.subplots_adjust(left=.07,right=.97,bottom=.09,top=.77,hspace=.45,wspace=.31)
 save(pdf,f,'06-trajectories')
 f=page('Что подтверждено и где границы проверки')
 done=[r for r in rows if r.get('status')=='evaluated'];steps=sum(r['joint_steps'] for r in done);accepted=sum(r['accepted_steps'] for r in done)
 text(f,.81,'Общий шаг поз и bias реально выполнен: %d / %d шагов принято.'%(accepted,steps),20)
 text(f,.71,'Входные кадры считаются отдельно от сохранённых ключевых поз.\nПроверены конечность, нормы кватернионов и отсутствие данных гироскопа из будущего.',18)
 text(f,.59,'162 CPU-теста проходят; 11 native GTSAM-тестов проходят.\nХеши всех 6 IMU CSV и sidecar совпали с протоколом.',18)
 rates=[r['frames']/r['wall_s'] for r in done if r.get('tracker')=='cotracker3'];required=[(r['frames']-1)/r['clip_s'] for r in done if not r['case'].endswith('-full')]
 text(f,.47,'RTX 5060 Ti 16 ГБ: %.2f–%.2f кадр/с по циклу обработки с готовой глубиной.\nЧастота подготовленных потоков: %.2f–%.2f кадр/с; обработка пока медленнее входного потока.'%(min(rates),max(rates),min(required),max(required)),18)
 text(f,.34,'Локальная ковариация bias условна и не калибрована; старые позы фиксированы.\nПодбор шага проверяет квадратичную visual-модель и точные gyro/prior факторы.',16)
 text(f,.22,'Confidence CT3 не меняет веса. Отдельная модель поправок треков\nи перенос исправленных запросов в трекер здесь ещё не включены.',17)
 text(f,.10,'Повторный запуск SP/CT3 может дать другие запросы ещё до включения гироскопа.\nНа M3ED/Rosario такие различия обнаружены; мелкие изменения APE не изолируют эффект gyro.',14)
 save(pdf,f,'07-verification')
print(out/'vio-native-joint-20261211.pdf')
