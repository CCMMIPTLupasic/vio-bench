import fitz
z=fitz.open('twig-spatial.pdf')
for k in range(0,len(z),6):
 d=fitz.open()
 p=d.new_page(width=1100,height=1044)
 for j in range(min(6,len(z)-k)):
    x,y=j%2*550,j//2*348
    p.show_pdf_page(fitz.Rect(x,y,x+550,y+347),z,k+j)
 p.get_pixmap().save(f'view-grid{k}.png')
