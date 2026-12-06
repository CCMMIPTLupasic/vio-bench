"""Extend the existing report with the saved GT length diagnostic."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/m3ed-length-oracle-20261206'
def load():return json.loads((OUT/'analysis.json').read_text()) if (OUT/'analysis.json').exists() else None
def summary():
 a=load()
 if not a:return ''
 r={x['variant']:x for x in a['results'] if x['source']=='first_proposal'}
 return f"M3ED: GT-поправка локальных длин даёт {r['baseline']['APE_m']:.3f} → {r['chord_3s']['APE_m']:.3f} м APE; {r['chord_3s']['MSE_reduction_percent']:.1f}% MSE устранено, большая часть ошибки остаётся. Диагностика, не метод."
def section():
 a=load()
 if not a:return ''
 labels={'baseline':'Исходный выход','native_step':'GT-длина каждого шага','chord_1s':'GT-хорда / окно 1 с','chord_3s':'GT-хорда / окно 3 с','chord_9s':'GT-хорда / окно 9 с'}
 rows=''.join(f"<tr><td>{s}</td><td>{labels[r['variant']]}</td><td>{r['APE_m']:.4f}</td><td>{r['RMSE_reduction_percent']:.1f}%</td><td>{r['MSE_reduction_percent']:.1f}%</td></tr>" for s in ('first_proposal','dynamic','raw') for r in a['results'] if r['source']==s)
 b=next(r for r in a['results'] if r['source']=='first_proposal' and r['variant']=='baseline')
 return f'''<section class="card" id="m3ed-length-oracle-20261206"><h2>M3ED: сколько ещё исправляет локальный масштаб · 06.12.2026</h2>
 <p><b>{summary()}</b></p><p>На тех же {a['GT_used']} / {a['GT_total']} отметках GT, одно выравнивание SE(3), масштаб оценки 1.
 Сохранены направления всех исходных перемещений; меняется только длина. В окнах общий положительный множитель равен отношению длин GT-хорды и оценённой хорды.
 Нет сбросов позиции к GT, отдельных выравниваний окон или экстраполяции GT. Границы окон делят исходные отрезки без изменения их направления.</p>
 <p>first_proposal — сохранённый причинный replay: первая стереопоправка фиксируется после прогрева; dynamic — сохранённые меняющиеся поправки; raw — выход до них.
 Глобальный Sim(3) первого варианта даёт только {b['Sim3_m']:.4f} м. Локальная GT-коррекция 1/3/9 с сходится к 3,25–3,26 м; оставшийся RMSE нельзя вычитать как независимый аддитивный компонент ошибки.</p>
 <div style="overflow-x:auto"><table><thead><tr><th>Источник</th><th>GT-диагностика</th><th>APE RMSE, м</th><th>Снижение RMSE</th><th>Снижение MSE</th></tr></thead><tbody>{rows}</tbody></table></div>
 <p><b>Интерпретация.</b> В испытанной коррекции остаётся около 77% исходной MSE. Приоритет — направления перемещения и форма траектории: привязка трека к поверхности, качество соответствий и вращения. Эта проверка не разделяет их вклад. Малый остаток глобального масштаба не означает отсутствия локальных метрических ошибок.</p>
 <p><b>Границы вывода.</b> GT используется в будущих концах окон; это офлайн oracle, не онлайн-метод и не строгая нижняя граница APE для всех возможных переменных масштабов. Нормы GT-хорд также содержат шум GT; замена каждого короткого шага чувствительна к нему. n=1, review:draft. Новых SP/CT3, CUDA или полных VO-прогонов нет; время этой CPU-диагностики не является временем метода.</p>
 <p><a href="../m3ed-length-oracle-20261206/analysis.json">Числа и проверки</a> · <a href="../m3ed-length-oracle-20261206/setup.json">Сетап и хеши</a></p></section>'''
