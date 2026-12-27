from pathlib import Path
p=Path('paper.py')
s=p.read_text().replace('arrow(.2,.5,.30,y);arrow(.56,y,.727,.5)','arrow(.178,.5,.344 if y>.5 else .323,y);arrow(.518 if y>.5 else .544,y,.745,.5)')
s=s.replace("ax.set_xlabel('Уменьшение ошибки, мм',fontsize=10,labelpad=8)","""from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: str(f'{x:g}').replace('.',',')))
    ax.set_xlabel('Уменьшение ошибки, мм',fontsize=10,labelpad=8)""")
s=s.replace('Один граф\'','Один граф\'').replace('В подсчёт входят','В подсчёт входят')
p.write_text(s)
