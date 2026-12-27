import fitz
d=fitz.open("twig-track-study.pdf")
for i,p in enumerate(d):
 a=p.get_text("blocks")
 print(i,round(min(b[0] for b in a)),round(max(b[2] for b in a)),p.rect.width,len(p.get_text()))
 p.get_pixmap(matrix=fitz.Matrix(.72,.72)).save(f"p{i}.png")
