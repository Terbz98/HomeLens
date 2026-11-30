"""Create a presentation PNG from a licensed house photo using HomeLens's Harris encoder."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont


def make_figure(image, out, attribution):
    from core import harris
    im=ImageOps.exif_transpose(image).convert('RGB')
    im=im.resize((harris.WIDTH,max(1,round(im.height*harris.WIDTH/im.width))))
    rgb=np.asarray(im).astype(float)
    gray=rgb[:,:,0]*.299+rgb[:,:,1]*.587+rgb[:,:,2]*.114
    _,_,r=harris.corner_response(gray)
    corners=harris.corners(r); edges=r < -harris.THRESHOLD
    edge_rgb=np.asarray(im).copy(); edge_rgb[edges]=(.35*edge_rgb[edges]+.65*np.array([0,190,255])).astype(np.uint8)
    edge_img=Image.fromarray(edge_rgb)
    corner_img=im.copy(); d=ImageDraw.Draw(corner_img)
    for y,x in zip(*np.where(corners)):
        d.ellipse((x-3,y-3,x+3,y+3),outline=(255,215,0),width=2)
    combined=edge_img.copy(); d=ImageDraw.Draw(combined)
    for y,x in zip(*np.where(corners)):
        d.ellipse((x-3,y-3,x+3,y+3),outline=(255,215,0),width=2)
    for i in (1,2):
        x=i*im.width//3; y=i*im.height//3
        d.line((x,0,x,im.height),fill=(255,255,255),width=1); d.line((0,y,im.width,y),fill=(255,255,255),width=1)
    def font(size):
        try:return ImageFont.truetype('DejaVuSans.ttf',size)
        except OSError:return ImageFont.load_default()
    W,H=1920,1080; canvas=Image.new('RGB',(W,H),'#ffffff'); draw=ImageDraw.Draw(canvas)
    draw.text((64,42),'What the Harris photo encoder detects',font=font(50),fill='#12233c')
    draw.text((64,108),'HomeLens • 3 × 3 spatial grid • 4 measurements per cell = 36 features',font=font(27),fill='#45566c')
    titles=['1  Input photo','2  Harris corners','3  Harris edges','4  Combined + feature grid']
    for i,(label,panel) in enumerate(zip(titles,[im,corner_img,edge_img,combined])):
        x=64+(i%2)*920;y=170+(i//2)*395
        draw.text((x,y),label,font=font(29),fill='#12233c')
        pic=ImageOps.contain(panel,(860,338),method=Image.Resampling.NEAREST)
        canvas.paste(pic,(x+(860-pic.width)//2,y+43+(338-pic.height)//2))
    draw.text((64,974),f'Yellow = detected corners ({int(corners.sum())}); blue = edge response; white = 3 × 3 grid.',font=font(23),fill='#26364d')
    draw.text((64,1010),attribution[:150]+' • visualization modified from source',font=font(20),fill='#45566c')
    Path(out).parent.mkdir(parents=True,exist_ok=True);canvas.save(out)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('photo',type=Path);p.add_argument('--out',type=Path,default=Path('reports/task5/harris_figure.png'));p.add_argument('--attribution',required=True,help='photo creator, source link/id and license')
    a=p.parse_args()
    with Image.open(a.photo) as image:make_figure(image,a.out,a.attribution)
    print(a.out)

if __name__=='__main__':main()
