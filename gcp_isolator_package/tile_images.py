"""Split large images into fixed-size overlapping tiles for model inference."""
import argparse,json
from pathlib import Path
from PIL import Image,ImageOps

def starts(n,size=640,overlap=128):
    if n<=size:return [0]
    stride=size-overlap; xs=list(range(0,n-size+1,stride))
    if xs[-1]!=n-size:xs.append(n-size)
    return xs
def main():
    p=argparse.ArgumentParser();p.add_argument('--images',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    src=Path(a.images);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);manifest=[]
    for f in sorted(x for x in src.rglob('*') if x.suffix.lower() in {'.jpg','.jpeg','.png','.tif','.tiff','.bmp','.webp'}):
        with Image.open(f) as im: image=ImageOps.exif_transpose(im).convert('RGB')
        w,h=image.size
        for y in starts(h):
            for x in starts(w):
                tile=Image.new('RGB',(640,640),(0,0,0));tile.paste(image.crop((x,y,min(w,x+640),min(h,y+640))),(0,0))
                name=f'{f.stem}_x{x}_y{y}.jpg';tile.save(out/name,quality=95)
                manifest.append({'tile':name,'source':str(f),'x':x,'y':y,'width':w,'height':h})
        image.close()
    (out/'tiles.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(f'TILES_CREATED {len(manifest)}')
if __name__=='__main__':main()
