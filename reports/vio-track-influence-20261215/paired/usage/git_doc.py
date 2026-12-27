from pathlib import Path
src=Path(__file__).parent.resolve()
dest=src.parents[3]/'vio-track-influence/tools/track_influence'
p=dest/'PAIRED.md'
if 'USAGE.md' not in p.read_text():
 a=p.read_text()
 p.write_text(a.replace('## Что показали', '[Продолжение с измерением вклада в градиент и вариантами модели](USAGE.md)\n\n## Что показали',1))
s=(src/'README.md').read_text()
s=s.replace('## Как повторить проверку','''Модули в этой ветке изолированы от пресета Balanced. В usage_hooks.py функция install(mode) подключается в отдельном процессе до запуска run_online.main() с лабораторным модулем sparse_frontend. В версии для репозитория добавлены проверки границ ключей и защита восстановления состояния. Точные файлы запусков сохранены в архиве. В conditional.py функция refine уточняет перенос с фиксированным поворотом, а combine объединяет готовые потоки поз с одинаковыми отсчётами. Тесты запускаются из корня ветки.

```sh
python -m pytest tools/track_influence -q
```

## Как повторить проверку из twig-uncertainty-sources.zip''')
(dest/'USAGE.md').write_text(s)
