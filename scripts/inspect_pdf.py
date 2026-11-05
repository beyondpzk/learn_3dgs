"""Render every page and create contact sheets for visual QA."""
from pathlib import Path
import fitz
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parents[1]
doc=fitz.open(ROOT/'output/pdf/3dgs-foundations.pdf')
out=ROOT/'output/qa';out.mkdir(exist_ok=True)
for pattern in ('page-*.png', 'contact-*.jpg'):
    for old in out.glob(pattern):
        old.unlink()
thumbs=[]
for i,page in enumerate(doc):
    pix=page.get_pixmap(matrix=fitz.Matrix(1.2,1.2))
    path=out/f'page-{i+1:03d}.png';pix.save(path)
    im=Image.open(path).convert('RGB');im.thumbnail((238,337))
    tile=Image.new('RGB',(250,367),'#dddddd');tile.paste(im,((250-im.width)//2,10))
    ImageDraw.Draw(tile).text((8,348),f'PDF page {i+1}',fill='black');thumbs.append(tile)
for start in range(0,len(thumbs),12):
    canvas=Image.new('RGB',(1000,1101),'white')
    for j,im in enumerate(thumbs[start:start+12]):canvas.paste(im,((j%4)*250,(j//4)*367))
    canvas.save(out/f'contact-{start//12+1}.jpg')
text='\n'.join(p.get_text() for p in doc)
(out/'extracted.txt').write_text(text)
print(f'Pages: {len(doc)}; rendered every page to {out}')
print(f'Text characters: {len(text)}; replacement glyphs: {text.count(chr(65533))}')
