from pathlib import Path
p=Path('paper.py')
s=p.read_text().replace('M3ED подаётся через два кадра на третий.', 'У M3ED взят каждый третий кадр.').replace("(.055,.05","(.055,.05").replace('Только от привязки q к своему треку','Эффект привязки q к своему треку').replace('На свежем кадре нет истории уточнений','Для последнего кадра пока есть одна оценка')
p.write_text(s)
p=Path('README.md')
s=p.read_text().replace('У fresh-кадра','У текущего кадра')
p.write_text(s)
