from pathlib import Path
root=Path.home()/'vb'
for folder in [root/'twig-velocity-20261217/extra',root/'twig-calibration-20261216',root/'twig-spatial-20261216']:
 print(folder,folder.exists())
 for ds in ('sand','city','ponds'):
    for path in [folder/ds,folder/('m3ed-'+ds)]:
        if path.exists():print(path,[d.name for d in path.iterdir()][:16],len(list(path.glob('images/mav0/cam0/data/*.png'))))
