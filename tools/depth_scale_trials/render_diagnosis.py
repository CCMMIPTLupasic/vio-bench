"""CPU scientific plots and synchronized source-video diagnostics."""
import csv,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'results/depth-scale-trials-20261203';OUT=D/'diagnosis-20261204'
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'.mpl-cache'))
os.environ.setdefault('XDG_CACHE_HOME',str(OUT/'.cache'))
sys.path.insert(0,'/tmp/vio-m3ed-video-deps')
import cv2,matplotlib
matplotlib.use('Agg');matplotlib.rcParams['svg.fonttype']='none'
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont

def toy():
    from late_depth import filter_rows
    point=np.array([0,0,0]);dst=np.array([1,3,5]);yes=np.ones(3,bool);no=~yes
    observed=np.ones(3)*.2;precision=np.ones(3)*1e5
    def test(pred,source):
        return filter_rows(point,dst,yes,no,observed,precision,np.ones(3)*pred,np.ones(3)*source,np.ones(3),np.zeros(3))[0].tolist()
    r=dict(kind='synthetic structural check; not a dataset intervention',true_optical_depth_m=5,assumed_wrong_depth_m=10,distinct_target_frames=dst.tolist(),perfect_temporal_and_stereo_consistency=True,wrong_pose_depth_and_source_depth=test(.1,.1),correct_target_prediction_but_wrong_source_depth=test(.2,.1),correct_depth_state=test(.2,.2),interpretation='Three mutually consistent perfect metric measurements can all be rejected by an already biased map; this does not prove which gate caused the real Terra failure.')
    assert not any(r['wrong_pose_depth_and_source_depth'])
    assert not any(r['correct_target_prediction_but_wrong_source_depth'])
    assert all(r['correct_depth_state'])
    (OUT/'gate-trap-check.json').write_text(json.dumps(r,indent=2))

def movie(case,results):
    start=time.perf_counter();trace=np.load(OUT/(case+'-trace.npz'))
    if case=='m3ed':
        folder=ROOT/'results/baseline-suite-20261127/m3ed-error-components/inputs'
        source=folder/'ride.mp4';meta=json.loads((folder/'video-export-result.json').read_text())
        rows=list(csv.DictReader((folder/'video-frame-map.csv').open()))
        camera=np.array([float(r['camera_timestamp_s']) for r in rows]);indices=np.array([int(r['camera_frame']) for r in rows]);video_times=np.array([float(r['video_time_s']) for r in rows]);fps=meta['fps'];origin=0.
        map_source=str((folder/'video-frame-map.csv').relative_to(ROOT));max_error=float(np.max(np.abs(camera-video_times)))
    else:
        folder=ROOT/'results/terrasentia-video-height-20261122';source=folder/'terrasentia-video-height-preview.mp4'
        mapping=np.load(folder/'synchronization.npz');camera=mapping['camera_time_s'];indices=mapping['camera_frame'];video_times=mapping['video_time_s'];fps=10.;origin=json.loads((folder/'data.json').read_text())['origin']
        map_source=str((folder/'synchronization.npz').relative_to(ROOT));max_error=float(np.max(np.abs(mapping['timestamp_error_s'])))
    t=trace['timestamp_s']-origin;duration=float(camera[-1])
    fig,axes=plt.subplots(2,1,figsize=(6.1,6.3),dpi=100)
    fig.subplots_adjust(left=.15,right=.98,top=.93,bottom=.10,hspace=.32)
    colors=dict(all='#246a96',drop='#b46712',late='#35805a')
    for mode in ('all','drop','late'):
        axes[0].plot(t,trace[mode+'_error_m'],label=mode,color=colors[mode],lw=1.5)
        w=results[mode]['chords'];q=np.array([(r['start_s']+r['end_s'])/2 for r in w])+t[0]
        axes[1].plot(q,[r['ratio'] for r in w],label=mode,color=colors[mode],lw=1.2)
    axes[0].set_ylabel('Ошибка позиции, м');axes[0].set_title('Один глобальный SE(3), масштаб 1',fontsize=11)
    axes[0].legend(fontsize=9);axes[1].set_ylabel('Длина хорды / GT');axes[1].axhline(1,color='#555555',ls='--',lw=.8)
    axes[1].set_title('Непересекающиеся окна ≈3с; GT-хорда >0,5м',fontsize=10)
    axes[1].set_xlabel('Время от первого кадра камеры, с')
    for ax in axes:ax.set_xlim(0,duration);ax.grid(alpha=.2)
    fig.savefig(OUT/(case+'-temporal.svg'));fig.savefig(OUT/(case+'-temporal.png'),dpi=140)
    fig.canvas.draw();background=Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert('RGB');boxes=[a.bbox for a in axes];W,H=background.size;plt.close(fig)
    fontdir=Path(matplotlib.get_data_path())/'fonts/ttf';font=lambda s:ImageFont.truetype(str(fontdir/'DejaVuSans.ttf'),s)
    cap=cv2.VideoCapture(str(source));assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==len(camera)
    assert abs(cap.get(cv2.CAP_PROP_FPS)-fps)<.01
    encoder=shutil.which('ffmpeg')
    if not encoder:encoder=str(Path(sys.executable).with_name('ffmpeg'))
    assert Path(encoder).exists(),encoder
    dest=OUT/(case+'-all-drop-late.mp4')
    cmd=[encoder,'-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r',str(fps),'-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','29','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
    with (OUT/(case+'-encode.log')).open('w') as log:
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
        for i,sec in enumerate(camera):
            ok,frame=cap.read();assert ok
            if case=='terrasentia':
                assert frame.shape[:2]==(620,1280),frame.shape
                frame=frame[60:420,:640] # camera only; old Z/IMU plots removed
            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            canvas=Image.new('RGB',(1280,720),'#f4f2ed');draw=ImageDraw.Draw(canvas)
            draw.text((12,14),case+' · all / drop / late-depth',font=font(23),fill='#19303a')
            draw.text((12,52),f'Кадр {indices[i]} · t={sec:.2f}с',font=font(17),fill='#19303a')
            canvas.paste(Image.fromarray(rgb),(0,100))
            notes=['SP/CT3 по тем же кешам · accel OFF','Графики — диагностика с GT после прогона.','Глобальное выравнивание распределяет ошибку','по маршруту: пик не означает момент сбоя.', 'Terra: GPS XY, Z=0 принято; высоты GT нет.' if case=='terrasentia' else 'M3ED: позиционная GT, ошибка в 3D.',f'Ошибка mapping видео↔камера ≤{max_error*1000:.2f}мс.']
            for j,text in enumerate(notes):draw.text((12,540+j*25),text,font=font(15),fill='#19303a')
            panel=background.copy();pd=ImageDraw.Draw(panel)
            for box in boxes:
                x=box.x0+sec/duration*box.width;pd.line([(x,H-box.y1),(x,H-box.y0)],fill='#bd2936',width=2)
            canvas.paste(panel,(660,55));proc.stdin.write(np.asarray(canvas).tobytes())
            if i in (0,len(camera)//2):canvas.save(OUT/(case+f'-check-{i}.png'))
        cap.release();proc.stdin.close();assert proc.wait(timeout=180)==0
    info=dict(case=case,frames=len(camera),fps=fps,source=str(source.relative_to(ROOT)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),video_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),video_bytes=dest.stat().st_size,frame_map=map_source,max_timestamp_mapping_error_s=max_error,fixed_plot_limits=True,GT_diagnostic_only=True,CPU_wall_s=time.perf_counter()-start)
    (OUT/(case+'-video.json')).write_text(json.dumps(info,indent=2));print(json.dumps(info),flush=True)

if __name__=='__main__':
    toy();r=json.loads((OUT/'diagnosis.json').read_text())
    for case in ('m3ed','terrasentia'):movie(case,r[case])
