"""Paired raw/cropped photo experiment. Leaves existing model and images untouched.

Optional crop CSV: property_id,left,top,right,bottom (normalized, manually reviewed).
Optional camera CSV: image_ref,heading_deg (verified panorama center or camera heading).
Without overrides, Mapillary metadata supplies approximate headings. Review crops.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from core.house_crop import bearing, signed_offset, house_view


def main():
    from dotenv import load_dotenv
    from core import house_features
    from core.embed import ENCODERS, embed_images
    from core.paths import DATA_DIR, ROOT, REPORTS_DIR
    from pipeline.train import load_inputs, with_house_features, train_sale_model, train_image_model
    from core.imagery.mapillary import MapillaryProvider, parse_image, FIELDS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--boxes', type=Path)
    p.add_argument('--headings', type=Path)
    p.add_argument('--encoders', nargs='+', choices=sorted(ENCODERS), default=sorted(ENCODERS))
    p.add_argument('--manual-only', action='store_true', help='use only manually verified crop boxes or headings')
    p.add_argument('--out', type=Path, default=REPORTS_DIR/'task5')
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    crop_dir=args.out/'crops'; crop_dir.mkdir(exist_ok=True)
    load_dotenv(ROOT/'.env'); token=os.getenv('MAPILLARY_TOKEN','')
    provider=MapillaryProvider(token)
    inputs=load_inputs(False)
    matches=pd.read_csv(inputs['paths']['matches'],dtype={'property_id':str,'image_ref':str})
    matches=matches.dropna(subset=['image_ref','property_id']).sort_values('image_distance_m').drop_duplicates('image_ref').drop_duplicates('property_id')
    boxes={} if args.boxes is None else {str(r.property_id):(r.left,r.top,r.right,r.bottom) for r in pd.read_csv(args.boxes,dtype={'property_id':str}).itertuples()}
    headings={} if args.headings is None else dict(pd.read_csv(args.headings,dtype={'image_ref':str})[['image_ref','heading_deg']].itertuples(index=False,name=None))
    audit=[]; pairs=[]
    for r in matches.to_dict('records'):
        ref=str(r['image_ref']); pid=str(r['property_id']); raw=DATA_DIR/'images'/str(r['file']); box=boxes.get(pid)
        status=dict(property_id=pid,image_ref=ref,creator=r.get('image_creator',''),license=r.get('image_license',''),source_file=str(raw),page_url='https://www.mapillary.com/app/?pKey='+ref)
        try:
            heading=headings.get(ref); pano=str(r.get('is_pano','')).lower() in ('true','1','yes')
            lat,lon=float(r['image_lat']),float(r['image_lon'])
            if box is None and heading is None and not args.manual_only:
                heading=r.get('compass_angle_deg')
                if heading is None or pd.isna(heading):
                    if not provider.configured: raise ValueError('no Mapillary token or verified heading')
                    if not ref.isdigit(): raise ValueError('invalid Mapillary photo id')
                    response=provider._get('https://graph.mapillary.com/'+ref,params={'fields':FIELDS},headers={'Authorization':'OAuth '+token})
                    if response.status_code!=200: raise ValueError('metadata lookup failed')
                    item=parse_image(response.json())
                    if item is None: raise ValueError('metadata missing')
                    heading=item.compass_angle; lat,lon=item.lat,item.lon; pano=item.is_pano
            if box is None and (heading is None or pd.isna(heading)): raise ValueError('missing heading or manual box')
            offset=None if box is not None else signed_offset(float(heading),bearing(lat,lon,float(r['lat']),float(r['lon'])))
            with Image.open(raw) as im:
                crop=house_view(im,offset,pano,box=box)
            out=crop_dir/(hashlib.sha256((pid+'|'+ref).encode()).hexdigest()[:24]+'.jpg')
            crop.save(out,quality=95)
            pairs.append((r,raw,out)); status.update(status='cropped',method='manual_box' if box is not None else ('verified_heading' if ref in headings else 'estimated_heading'),offset_deg=offset,crop_file=str(out),is_pano=pano)
        except (ValueError,OSError,KeyError,TypeError) as exc:
            status.update(status='skipped',reason=type(exc).__name__+': '+str(exc))
        except Exception as exc:
            status.update(status='skipped',reason=type(exc).__name__)
        audit.append(status)
    pd.DataFrame(audit).to_csv(args.out/'crop_audit.csv',index=False)
    report={'candidate_photos':len(matches),'cropped_photos':len(pairs),'encoders':{},'note':'Paired subset; estimated camera geometry is approximate; no production model replaced.'}
    if not pairs:
        (args.out/'comparison.json').write_text(json.dumps(report,indent=2)); raise SystemExit('No usable cropped photos. See crop_audit.csv.')
    sales=inputs['sales']; cols=()
    if inputs['house'] is not None:
        sales,_=with_house_features(sales,inputs['house']); cols=tuple(house_features.FEATURE_COLUMNS)
    base,_=train_sale_model(sales,inputs['history'],cols)
    if base is None: raise SystemExit('Not enough sale records')
    for name in args.encoders:
        rows=[]; original=[]; cropped=[]
        for start in range(0,len(pairs),32):
            chunk=pairs[start:start+32]
            try:
                a=embed_images([p[1].read_bytes() for p in chunk],name)
                b=embed_images([p[2].read_bytes() for p in chunk],name)
                if not (np.isfinite(a).all() and np.isfinite(b).all()): raise ValueError('nonfinite embedding')
                rows.extend(p[0] for p in chunk); original.extend(a); cropped.extend(b)
            except Exception:
                for r,raw,crop in chunk:
                    try:
                        a=embed_images([raw.read_bytes()],name)[0]; b=embed_images([crop.read_bytes()],name)[0]
                        if np.isfinite(a).all() and np.isfinite(b).all(): rows.append(r); original.append(a); cropped.append(b)
                    except Exception: pass
        if not rows: report['encoders'][name]={'status':'no paired embeddings'}; continue
        paired=pd.DataFrame(rows); refs=paired.image_ref.to_numpy(dtype=str)
        _,a=train_image_model(base,paired,refs,np.asarray(original),name)
        _,b=train_image_model(base,paired,refs,np.asarray(cropped),name)
        assert a['rows_with_photo']==b['rows_with_photo']
        block={'raw':a,'cropped':b}
        if a['status']==b['status']=='trained':
            ma=a['test_rows_with_photo']['location_plus_photo']['mae']; mb=b['test_rows_with_photo']['location_plus_photo']['mae']
            block.update(raw_test_mae=ma,cropped_test_mae=mb,mae_reduction_pct=100*(ma-mb)/ma if ma else None)
        report['encoders'][name]=block
        (args.out/'comparison.json').write_text(json.dumps(report,indent=2))
    (args.out/'comparison.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
