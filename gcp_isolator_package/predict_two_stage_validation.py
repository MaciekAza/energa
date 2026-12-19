"""Two-stage validation: detect pole heads, crop at native resolution, segment insulators."""
import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image, ImageDraw, ImageFont, ImageOps


def gcs_path(value):
    if value.startswith('gs://'):
        rel = PurePosixPath(value[5:])
        if not rel.parts or rel.is_absolute() or '..' in rel.parts:
            raise ValueError(f'Invalid GCS URI: {value}')
        return Path('/gcs').joinpath(*rel.parts)
    return Path(value)


def safe_name(value):
    return re.sub(r'[^A-Za-z0-9._-]+', '_', Path(value).name)


def read_json(value):
    return json.loads(gcs_path(value).read_text(encoding='utf-8-sig'))


def unique_by_name(rows, label):
    indexed = {}
    for row in rows:
        name = PurePosixPath(row['file_name'].replace('\\', '/')).name.casefold()
        if name in indexed:
            raise ValueError(f'Duplicate basename in {label}: {name}. Need unique validation filenames.')
        indexed[name] = row
    return indexed


def load_dataset(coco_uri, images_uri, split_uri, kind):
    coco = read_json(coco_uri)
    images_root = gcs_path(images_uri)
    images = {int(row['id']): row for row in coco['images']}
    categories = {int(row['id']): row['name'] for row in coco.get('categories', [])}
    annotations = defaultdict(list)
    for ann in coco.get('annotations', []):
        name = categories.get(int(ann['category_id']))
        if kind == 'pole' and name == 'GORA_SLUPA':
            annotations[int(ann['image_id'])].append(ann)
        elif kind == 'insulator' and name and name.strip().lower() != '_background_':
            annotations[int(ann['image_id'])].append(ann)
    split = read_json(split_uri)
    selected = split.get('validation_images') if kind == 'pole' else split.get('positive_validation')
    if not selected:
        raise ValueError(f'{kind} validation split is empty or has unexpected format')
    records = []
    for entry in selected:
        image_id = int(entry.get('image_id', entry.get('id')))
        row = images.get(image_id)
        if row is None:
            raise ValueError(f'{kind} split references missing COCO image id {image_id}')
        rel = PurePosixPath(row['file_name'].replace('\\', '/'))
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError(f'Unsafe COCO file_name: {rel}')
        filename = images_root.joinpath(*rel.parts)
        if not filename.is_file():
            raise FileNotFoundError(f'{kind} validation image is missing: {filename}')
        records.append({'id': image_id, 'file_name': str(rel), 'path': filename,
                        'width': int(row['width']), 'height': int(row['height']),
                        'annotations': annotations.get(image_id, []), 'kind': kind,
                        'categories': categories})
    return records


def load_pole_model(model_uri, torch):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.rpn import AnchorGenerator, RPNHead
    checkpoint = torch.load(gcs_path(model_uri), map_location='cpu', weights_only=False)
    cfg = checkpoint['model_config']
    model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None,
                                    min_size=cfg['min_size'], max_size=cfg['max_size'],
                                    box_detections_per_img=300, box_score_thresh=0.001)
    anchors = AnchorGenerator(sizes=tuple(tuple(x) for x in cfg['anchor_sizes']),
                              aspect_ratios=tuple(tuple(x) for x in cfg['anchor_aspect_ratios']))
    model.rpn.anchor_generator = anchors
    model.rpn.head = RPNHead(model.backbone.out_channels, anchors.num_anchors_per_location()[0])
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, cfg['num_classes'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def load_insulator_model(model_uri, torch):
    from torchvision.models.detection import maskrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
    checkpoint = torch.load(gcs_path(model_uri), map_location='cpu', weights_only=False)
    cfg = checkpoint['model_config']
    model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None,
                                  min_size=cfg['min_size'], max_size=cfg['max_size'])
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, cfg['num_classes'])
    mask_features = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(mask_features, 256, cfg['num_classes'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    labels = {int(k): v for k, v in checkpoint['label_to_name'].items()}
    return model, cfg, labels


def oriented_box(box, raw_size, orientation):
    x1, y1, x2, y2 = box
    w, h = raw_size
    if orientation == 2: return [w-x2, y1, w-x1, y2]
    if orientation == 3: return [w-x2, h-y2, w-x1, h-y1]
    if orientation == 4: return [x1, h-y2, x2, h-y1]
    if orientation == 5: return [y1, x1, y2, x2]
    if orientation == 6: return [h-y2, x1, h-y1, x2]
    if orientation == 7: return [h-y2, w-x2, h-y1, w-x1]
    if orientation == 8: return [y1, w-x2, y2, w-x1]
    return [x1, y1, x2, y2]


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    ab = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return inter / max(1e-12, aa+ab-inter)


def match_boxes(preds, gts, threshold):
    matched, tp = set(), set()
    for idx in sorted(range(len(preds)), key=lambda i: preds[i]['score'], reverse=True):
        choices = [(box_iou(preds[idx]['box'], gt), j) for j, gt in enumerate(gts) if j not in matched]
        score, gtidx = max(choices, default=(0.0, None))
        if gtidx is not None and score >= threshold:
            matched.add(gtidx); tp.add(idx); preds[idx]['matched_gt'] = gtidx; preds[idx]['iou'] = score
        else:
            preds[idx]['matched_gt'] = None; preds[idx]['iou'] = score
    return {'tp': len(tp), 'fp': len(preds)-len(tp), 'fn': len(gts)-len(matched),
            'matched_pred_indices': tp, 'matched_gt_indices': matched}


def load_insulator_gt(record, name_to_label, oriented_size):
    result = []
    w, h = oriented_size
    for ann in record.get('annotations', []):
        label_name = record['categories'][int(ann['category_id'])]
        if label_name not in name_to_label:
            continue
        segmentation = ann.get('segmentation')
        if not isinstance(segmentation, list) or not segmentation:
            continue
        rings = []
        for ring in segmentation:
            if isinstance(ring, list) and len(ring) >= 6:
                rings.append([(float(ring[i]), float(ring[i+1])) for i in range(0, len(ring)-1, 2)])
        if not rings:
            continue
        xs = [p[0] for ring in rings for p in ring]; ys = [p[1] for ring in rings for p in ring]
        x0, y0 = max(0, math.floor(min(xs))), max(0, math.floor(min(ys)))
        x1, y1 = min(w, math.ceil(max(xs))+1), min(h, math.ceil(max(ys))+1)
        if x1 <= x0 or y1 <= y0: continue
        mask = Image.new('1', (x1-x0, y1-y0), 0)
        draw = ImageDraw.Draw(mask)
        for ring in rings:
            draw.polygon([(x-x0, y-y0) for x, y in ring], fill=1)
        result.append({'label': name_to_label[label_name], 'name': label_name,
                       'origin': (x0, y0), 'mask': mask, 'box': [x0, y0, x1, y1]})
    return result


def mask_iou(a, b):
    ax, ay = a['origin']; bx, by = b['origin']
    aw, ah = a['mask'].size; bw, bh = b['mask'].size
    x0, y0 = max(ax,bx), max(ay,by); x1, y1 = min(ax+aw,bx+bw), min(ay+ah,by+bh)
    full_a=a['mask'].convert('L'); full_b=b['mask'].convert('L')
    area_a = int(full_a.histogram()[255]); area_b = int(full_b.histogram()[255])
    full_a.close(); full_b.close()
    inter = 0
    if x1 > x0 and y1 > y0:
        aa = a['mask'].crop((x0-ax,y0-ay,x1-ax,y1-ay)).convert('L')
        bb = b['mask'].crop((x0-bx,y0-by,x1-bx,y1-by)).convert('L')
        import numpy as np
        inter = int(((np.asarray(aa) > 0) & (np.asarray(bb) > 0)).sum())
        aa.close(); bb.close()
    return inter / max(1, area_a+area_b-inter)


def mask_overlap_over_smaller(a, b):
    """Return intersection divided by the smaller mask area, useful for tile duplicates."""
    ax, ay = a['origin']; bx, by = b['origin']
    aw, ah = a['mask'].size; bw, bh = b['mask'].size
    x0, y0 = max(ax,bx), max(ay,by); x1, y1 = min(ax+aw,bx+bw), min(ay+ah,by+bh)
    full_a=a['mask'].convert('L'); full_b=b['mask'].convert('L')
    area_a = int(full_a.histogram()[255]); area_b = int(full_b.histogram()[255])
    full_a.close(); full_b.close()
    if x1 <= x0 or y1 <= y0:
        return 0.0
    import numpy as np
    aa = a['mask'].crop((x0-ax,y0-ay,x1-ax,y1-ay)).convert('L')
    bb = b['mask'].crop((x0-bx,y0-by,x1-bx,y1-by)).convert('L')
    inter = int(((np.asarray(aa) > 0) & (np.asarray(bb) > 0)).sum())
    aa.close(); bb.close()
    return inter / max(1, min(area_a, area_b))


def merge_masks(a, b):
    """Union two global-coordinate masks while retaining the higher-scored record."""
    from PIL import ImageChops
    ax, ay = a['origin']; bx, by = b['origin']
    aw, ah = a['mask'].size; bw, bh = b['mask'].size
    x0, y0 = min(ax,bx), min(ay,by)
    x1, y1 = max(ax+aw,bx+bw), max(ay+ah,by+bh)
    canvas_a = Image.new('L',(x1-x0,y1-y0),0)
    canvas_b = Image.new('L',(x1-x0,y1-y0),0)
    mask_a=a['mask'].convert('L'); mask_b=b['mask'].convert('L')
    canvas_a.paste(mask_a,(ax-x0,ay-y0))
    canvas_b.paste(mask_b,(bx-x0,by-y0))
    merged = ImageChops.lighter(canvas_a,canvas_b)
    canvas_a.close(); canvas_b.close(); mask_a.close(); mask_b.close()
    a['mask'].close(); b['mask'].close()
    a['origin']=(x0,y0); a['mask']=merged
    a['box']=[min(a['box'][0],b['box'][0]),min(a['box'][1],b['box'][1]),
              max(a['box'][2],b['box'][2]),max(a['box'][3],b['box'][3])]
    a['tile_sources'].extend(source for source in b['tile_sources'] if source not in a['tile_sources'])
    return a


def deduplicate_tile_predictions(candidates):
    """Merge same-class duplicates when separate tiles or pole crops see one mask."""
    kept=[]; merged_count=0
    for candidate in sorted(candidates,key=lambda item:item['score'],reverse=True):
        duplicate=None
        for existing in kept:
            if existing['label']!=candidate['label']:
                continue
            if set(existing['tile_sources']).intersection(candidate['tile_sources']):
                continue
            ex,ey=existing['origin']; cx,cy=candidate['origin']
            ew,eh=existing['mask'].size; cw,ch=candidate['mask'].size
            if min(ex+ew,cx+cw)<=max(ex,cx) or min(ey+eh,cy+ch)<=max(ey,cy):
                continue
            overlap=mask_overlap_over_smaller(existing,candidate)
            iou=mask_iou(existing,candidate)
            if overlap>=0.75 or iou>=0.50:
                duplicate=existing
                break
        if duplicate is None:
            kept.append(candidate)
        else:
            merge_masks(duplicate,candidate)
            merged_count+=1
    return kept,merged_count


def mask_bbox(mask):
    bbox = mask.getbbox()
    if bbox is None: return None
    x0,y0,x1,y1=bbox
    return {'origin': (x0,y0), 'mask': mask.crop(bbox)}


def predict_poles(model, raw_image, torch, pil_to_tensor, score_threshold, nms_iou, orientation):
    from torchvision.ops import nms
    tensor = pil_to_tensor(raw_image.convert('RGB')).float().div_(255.0)
    with torch.inference_mode(): pred = model([tensor])[0]
    boxes, scores = pred['boxes'].cpu(), pred['scores'].cpu()
    keep = nms(boxes, scores, nms_iou).tolist()
    raw_w, raw_h = raw_image.size
    found=[]
    for i in keep:
        score=float(scores[i])
        if score < score_threshold: continue
        box=oriented_box([float(x) for x in boxes[i]], (raw_w,raw_h), orientation)
        found.append({'box': box, 'score':score})
    return found


def tile_starts(length, tile, overlap):
    if length <= tile: return [0]
    step=tile-overlap
    starts=list(range(0,length-tile+1,step))
    if starts[-1] != length-tile: starts.append(length-tile)
    return starts


def centered_pole_crop_box(box, image_size, minimum_size, padding_fraction):
    """Expand a detection around its center to at least one native-resolution model tile."""
    width,height=image_size
    x1,y1,x2,y2=box
    center_x=(x1+x2)/2; center_y=(y1+y2)/2
    crop_w=min(width,max(minimum_size,math.ceil((x2-x1)*(1+2*padding_fraction))))
    crop_h=min(height,max(minimum_size,math.ceil((y2-y1)*(1+2*padding_fraction))))
    left=max(0,min(width-crop_w,math.floor(center_x-crop_w/2)))
    top=max(0,min(height-crop_h,math.floor(center_y-crop_h/2)))
    return (left,top,left+crop_w,top+crop_h)


def infer_insulators(model, cfg, crop_specs, full_size, names, torch, pil_to_tensor,
                     threshold, overlap):
    tile=int(cfg['crop_size']); W,H=full_size
    candidates=[]; tile_count=0
    for pole_index, (crop, origin) in enumerate(crop_specs,1):
        cw,ch=crop.size
        for y in tile_starts(ch,tile,overlap):
            for x in tile_starts(cw,tile,overlap):
                tile_img=Image.new('RGB',(tile,tile),(0,0,0))
                tile_img.paste(crop.crop((x,y,min(cw,x+tile),min(ch,y+tile))),(0,0))
                tensor=pil_to_tensor(tile_img).float().div_(255.0)
                with torch.inference_mode(): output=model([tensor])[0]
                valid_w=min(tile,cw-x); valid_h=min(tile,ch-y)
                for i,score in enumerate(output['scores'].tolist()):
                    if score < threshold: continue
                    label=int(output['labels'][i]); box=output['boxes'][i].tolist()
                    mask=(output['masks'][i,0].cpu().numpy() >= 0.5).astype('uint8')*255
                    pm=Image.fromarray(mask,'L').crop((0,0,valid_w,valid_h))
                    mb=mask_bbox(pm)
                    pm.close()
                    if mb is None: continue
                    mx,my=mb['origin']; gx=origin[0]+x+mx; gy=origin[1]+y+my
                    global_box=[max(0,origin[0]+x+box[0]),max(0,origin[1]+y+box[1]),
                                min(W,origin[0]+x+box[2]),min(H,origin[1]+y+box[3])]
                    tile_name=f'pole_{pole_index:03d}/tile_x{x:06d}_y{y:06d}'
                    candidates.append({'label':label,'name':names[label],'score':float(score),
                        'box':global_box,'mask':mb['mask'],'origin':(gx,gy),'tile':tile_name,
                        'tile_sources':[tile_name],'pole_index':pole_index})
                tile_count+=1; tile_img.close(); del tensor, output
    kept,merged_count=deduplicate_tile_predictions(candidates)
    return kept,tile_count,merged_count


def match_masks(preds, gts, threshold, labels):
    used=set(); matched_preds=set(); matrix={str(r):{str(c):0 for c in [0,*labels]} for r in [0,*labels]}
    counts={n:Counter() for n in labels.values()}
    for pi in sorted(range(len(preds)),key=lambda i:preds[i]['score'],reverse=True):
        options=[(mask_iou(preds[pi],gt),j) for j,gt in enumerate(gts) if j not in used]
        iou,gi=max(options,default=(0,None))
        if gi is not None and iou>=threshold:
            used.add(gi); matched_preds.add(pi); preds[pi]['match_iou']=iou; preds[pi]['matched_gt']=gi
            gtlabel=gts[gi]['label']; plabel=preds[pi]['label']; matrix[str(gtlabel)][str(plabel)]+=1
            if gtlabel==plabel: counts[labels[plabel]]['tp']+=1
            else: counts[labels[gtlabel]]['fn']+=1; counts[labels[plabel]]['fp']+=1
        else:
            preds[pi]['match_iou']=iou; preds[pi]['matched_gt']=None
            matrix['0'][str(preds[pi]['label'])]+=1; counts[labels[preds[pi]['label']]]['fp']+=1
    for gi,gt in enumerate(gts):
        if gi not in used:
            matrix[str(gt['label'])]['0']+=1; counts[labels[gt['label']]]['fn']+=1
    for name in counts:
        counts[name]['tp']=int(counts[name]['tp']); counts[name]['fp']=int(counts[name]['fp']); counts[name]['fn']=int(counts[name]['fn'])
    return counts,matrix,matched_preds,used


def draw_box_overlay(image, gt_boxes, predictions, stats, output, gt_available=True):
    canvas=image.copy(); draw=ImageDraw.Draw(canvas); font=ImageFont.load_default(); width=max(3,round(max(image.size)/3000))
    for b in gt_boxes: draw.rectangle(b,outline=(0,230,70),width=width)
    matched=stats['matched_pred_indices']; matched_gt=stats['matched_gt_indices']
    for i,p in enumerate(predictions):
        color=(30,190,255) if i in matched else ((255,40,40) if gt_available else (255,190,30))
        draw.rectangle(p['box'],outline=color,width=width)
        draw.text((p['box'][0],max(0,p['box'][1]-18)),f"GORA_SLUPA {p['score']:.2f}",fill=color,stroke_width=2,stroke_fill='black',font=font)
    for i,b in enumerate(gt_boxes):
        if i not in matched_gt:
            draw.text((b[0],b[1]),'FN GORA_SLUPA',fill=(255,0,220),stroke_width=2,stroke_fill='black',font=font)
    canvas.save(output,quality=95,subsampling=0); canvas.close()


def draw_mask_overlay(image, gt_masks, preds, matched_preds, matched_gt, output, gt_available=True):
    canvas=image.copy(); font=ImageFont.load_default(); width=max(3,round(max(image.size)/3000))
    for i,p in enumerate(preds):
        x,y=p['origin']; mask=p['mask'].convert('L'); color=(40,150,255) if i in matched_preds else ((255,35,35) if gt_available else (255,190,30))
        patch=canvas.crop((x,y,x+mask.width,y+mask.height)); tint=Image.new('RGB',patch.size,color)
        patch.paste(Image.blend(patch,tint,0.38),(0,0),mask); canvas.paste(patch,(x,y));
        ImageDraw.Draw(canvas).text((p['box'][0],max(0,p['box'][1]-16)),f"{p['name']} {p['score']:.2f}",fill=color,stroke_width=2,stroke_fill='black',font=font)
        patch.close(); tint.close()
    from PIL import ImageChops, ImageFilter
    draw=ImageDraw.Draw(canvas)
    for i,gt in enumerate(gt_masks):
        x,y=gt['origin']; base=gt['mask'].convert('L')
        edge=ImageChops.subtract(base.filter(ImageFilter.MaxFilter(3)),base.filter(ImageFilter.MinFilter(3)))
        patch=canvas.crop((x,y,x+base.width,y+base.height)); tint=Image.new('RGB',patch.size,(0,230,70))
        patch.paste(Image.blend(patch,tint,0.9),(0,0),edge); canvas.paste(patch,(x,y))
        if i not in matched_gt: ImageDraw.Draw(canvas).text((x,y),'FN '+gt['name'],fill=(255,0,220),stroke_width=2,stroke_fill='black',font=font)
        patch.close(); tint.close(); base.close(); edge.close()
    canvas.save(output,quality=95,subsampling=0); canvas.close()


def main():
    p=argparse.ArgumentParser(description='Two-stage pole then insulator validation on full original photos')
    for arg in ('pole-model','pole-coco','pole-images','pole-split-manifest','insulator-model','comparison-insulator-model','insulator-coco','insulator-images','insulator-split-manifest','out'):
        p.add_argument('--'+arg,required=True)
    p.add_argument('--pole-score-threshold',type=float,default=0.7); p.add_argument('--pole-nms-iou',type=float,default=0.35)
    p.add_argument('--pole-match-iou',type=float,default=0.3); p.add_argument('--insulator-score-threshold',type=float,default=0.7)
    p.add_argument('--mask-match-iou',type=float,default=0.3); p.add_argument('--tile-overlap',type=int,default=128)
    p.add_argument('--pole-padding-fraction',type=float,default=0.2); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--max-images',type=int); args=p.parse_args()
    import torch
    from torchvision.transforms.functional import pil_to_tensor
    torch.set_num_threads(args.threads); Image.MAX_IMAGE_PIXELS=120_000_000
    pole_rows=load_dataset(args.pole_coco,args.pole_images,args.pole_split_manifest,'pole')
    iso_rows=load_dataset(args.insulator_coco,args.insulator_images,args.insulator_split_manifest,'insulator')
    # Merge matching validation photos by basename, while retaining the two independent GT sources.
    merged={}
    for row in pole_rows+iso_rows:
        key=Path(row['file_name']).name.casefold()
        if key not in merged: merged[key]={'key':key,'pole':None,'insulator':None,'source':row}
        item=merged[key]
        if item[row['kind']] is not None: raise ValueError(f'Duplicate validation basename: {key}')
        item[row['kind']]=row
        a=(item['source']['width'],item['source']['height']); b=(row['width'],row['height'])
        if a!=b and a!=b[::-1]:
            raise ValueError(f'Same basename has incompatible COCO dimensions: {key}, {a} versus {b}')
    records=list(merged.values())
    if args.max_images: records=records[:args.max_images]
    out=gcs_path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise FileExistsError(f'Use a fresh --out prefix: {out}')
    pole_model=load_pole_model(args.pole_model,torch)
    iso_model,iso_cfg,labels=load_insulator_model(args.insulator_model,torch)
    old_iso_model,old_iso_cfg,old_labels=load_insulator_model(args.comparison_insulator_model,torch)
    if int(old_iso_cfg['crop_size'])!=int(iso_cfg['crop_size']):
        raise ValueError(f'Cannot compare models trained with different crop sizes: new={iso_cfg["crop_size"]}, old={old_iso_cfg["crop_size"]}')
    common_names=sorted(set(labels.values())|set(old_labels.values()))
    evaluation_labels={i+1:name for i,name in enumerate(common_names)}
    names_to_labels={name:index for index,name in evaluation_labels.items()}
    pole_metrics=[]; iso_metrics={'new':[],'old':[]}; all_photos=[]; total_started=time.perf_counter()
    print(f'TWO_STAGE_STARTED photos={len(records)} pole_validation={len(pole_rows)} insulator_validation={len(iso_rows)}',flush=True)
    for number,record in enumerate(records,1):
        source=record['source']; photo_key=f"{number:04d}_{safe_name(source['file_name'])}"
        photo_dir=out/'photos'/photo_key; photo_dir.mkdir(parents=True,exist_ok=True)
        original=source['path']
        with Image.open(original) as src:
            raw=src.convert('RGB'); exif_orientation=src.getexif().get(274,1) or 1
            oriented=ImageOps.exif_transpose(src).convert('RGB')
        W,H=oriented.size; raw_size=raw.size
        if record['pole'] is not None and raw_size!=(record['pole']['width'],record['pole']['height']):
            raise ValueError(f'Pole COCO dimensions do not match raw photo {source["file_name"]}: {raw_size}')
        if record['insulator'] is not None and (W,H)!=(record['insulator']['width'],record['insulator']['height']):
            raise ValueError(f'Insulator COCO dimensions do not match EXIF-oriented photo {source["file_name"]}: {(W,H)}')
        if (exif_orientation!=1):
            pole_preds=predict_poles(pole_model,raw,torch,pil_to_tensor,args.pole_score_threshold,args.pole_nms_iou,exif_orientation)
        else:
            pole_preds=predict_poles(pole_model,raw,torch,pil_to_tensor,args.pole_score_threshold,args.pole_nms_iou,1)
        pole_gts=[]; pole_gt_available=record['pole'] is not None
        if pole_gt_available:
            for ann in record['pole']['annotations']:
                b=[float(x) for x in ann['bbox']]; rawbox=[b[0],b[1],b[0]+b[2],b[1]+b[3]]
                pole_gts.append(oriented_box(rawbox,raw_size,exif_orientation))
            pstats=match_boxes(pole_preds,pole_gts,args.pole_match_iou)
            pole_metrics.append({'photo':photo_key,'tp':pstats['tp'],'fp':pstats['fp'],'fn':pstats['fn']})
        else: pstats={'tp':None,'fp':None,'fn':None,'matched_pred_indices':set(),'matched_gt_indices':set()}
        draw_box_overlay(oriented,pole_gts,pole_preds,pstats,photo_dir/'01_pole_detection.jpg',pole_gt_available)
        crops=[]
        crop_records=[]
        for i,pred in enumerate(pole_preds,1):
            box=centered_pole_crop_box(pred['box'],(W,H),int(iso_cfg['crop_size']),args.pole_padding_fraction)
            if box[2]<=box[0] or box[3]<=box[1]: continue
            crop=oriented.crop(box)
            crops.append((crop,(box[0],box[1])))
            crop_records.append({'pole_prediction_index':i,'score':pred['score'],
                'pole_box_xyxy':[round(float(v),1) for v in pred['box']],
                'crop_box_xyxy':list(box),'crop_size':[crop.width,crop.height],
                'padding_fraction':args.pole_padding_fraction})
        iso_preds,tile_count,merged_duplicates=infer_insulators(iso_model,iso_cfg,crops,(W,H),labels,torch,pil_to_tensor,args.insulator_score_threshold,args.tile_overlap)
        old_iso_preds,old_tile_count,old_merged_duplicates=infer_insulators(old_iso_model,old_iso_cfg,crops,(W,H),old_labels,torch,pil_to_tensor,args.insulator_score_threshold,args.tile_overlap)
        iso_gt_available=record['insulator'] is not None
        gt_masks=load_insulator_gt(record['insulator'],names_to_labels,(W,H)) if iso_gt_available else []
        if iso_gt_available:
            for prediction in [*iso_preds,*old_iso_preds]:
                prediction['label']=names_to_labels[prediction['name']]
            new_per_class,new_matrix,matches,gtmatches=match_masks(iso_preds,gt_masks,args.mask_match_iou,evaluation_labels)
            old_per_class,old_matrix,old_matches,old_gtmatches=match_masks(old_iso_preds,gt_masks,args.mask_match_iou,evaluation_labels)
            new_photo_metrics={name:{key:int(counts.get(key,0)) for key in ('tp','fp','fn')}
                               for name,counts in new_per_class.items()}
            old_photo_metrics={name:{key:int(counts.get(key,0)) for key in ('tp','fp','fn')}
                               for name,counts in old_per_class.items()}
            iso_metrics['new'].append({'photo':photo_key,'per_class':new_photo_metrics,'confusion_matrix':new_matrix})
            iso_metrics['old'].append({'photo':photo_key,'per_class':old_photo_metrics,'confusion_matrix':old_matrix})
        else:
            matches=set(); gtmatches=set(); old_matches=set(); old_gtmatches=set(); new_matrix=None; old_matrix=None
            new_photo_metrics=None; old_photo_metrics=None
        draw_mask_overlay(oriented,gt_masks,iso_preds,matches,gtmatches,photo_dir/'02_insulator_masks.jpg',iso_gt_available)
        for gt in gt_masks: gt['mask'].close()
        oriented.close(); raw.close()
        pole_prediction_records=[{'box_xyxy':[round(float(v),1) for v in pred['box']],
            'score':pred['score'],'matched_gt':pred.get('matched_gt'),'box_iou':pred.get('iou')}
            for pred in pole_preds]
        insulator_prediction_records=[{'class':pred['name'],'score':pred['score'],
            'box_xyxy':[round(float(v),1) for v in pred['box']],
            'mask_origin_xy':list(pred['origin']),'mask_size':list(pred['mask'].size),
            'merged_tile_sources':pred['tile_sources'],'merged_duplicate_count':len(pred['tile_sources'])-1,
            'pole_crop_index':pred['pole_index'],'matched_gt':pred.get('matched_gt'),
            'mask_iou':pred.get('match_iou')} for pred in iso_preds]
        old_insulator_prediction_records=[{'class':pred['name'],'score':pred['score'],
            'box_xyxy':[round(float(v),1) for v in pred['box']],
            'merged_duplicate_count':len(pred['tile_sources'])-1,
            'matched_gt':pred.get('matched_gt'),'mask_iou':pred.get('match_iou')}
            for pred in old_iso_preds]
        photo_record={'photo':photo_key,'source_file':source['file_name'],'raw_size':list(raw_size),'oriented_size':[W,H],
            'output_images':[f'photos/{photo_key}/01_pole_detection.jpg',f'photos/{photo_key}/02_insulator_masks.jpg'],
            'pole_ground_truth_available':pole_gt_available,'insulator_ground_truth_available':iso_gt_available,
            'pole_predictions':len(pole_preds),'pole_crop_count':len(crops),'insulator_tiles':tile_count,'insulator_predictions':len(iso_preds),
            'insulator_tile_duplicates_merged':merged_duplicates,
            'old_insulator_tiles':old_tile_count,'old_insulator_predictions':len(old_iso_preds),
            'old_insulator_tile_duplicates_merged':old_merged_duplicates,
            'pole_crop_regions':crop_records,'pole_prediction_details':pole_prediction_records,
            'new_insulator_prediction_details':insulator_prediction_records,
            'old_insulator_prediction_details':old_insulator_prediction_records,
            'pole_metrics':{'tp':pstats['tp'],'fp':pstats['fp'],'fn':pstats['fn']},
            'new_insulator_metrics_per_class':new_photo_metrics,
            'old_insulator_metrics_per_class':old_photo_metrics,
            'new_insulator_confusion_matrix':new_matrix,'old_insulator_confusion_matrix':old_matrix}
        all_photos.append(photo_record)
        for crop,_ in crops: crop.close()
        print(f'TWO_STAGE_PHOTO_OK {number}/{len(records)} file={source["file_name"]} poles={len(pole_preds)} crops={len(crops)} new_masks={len(iso_preds)} old_masks={len(old_iso_preds)} merged_new={merged_duplicates} merged_old={old_merged_duplicates}',flush=True)
    pole_totals={k:sum(r[k] for r in pole_metrics) for k in ('tp','fp','fn')}
    iso_totals={}; iso_matrices={}
    for version in ('new','old'):
        iso_totals[version]={name:{k:sum(row['per_class'].get(name,{}).get(k,0) for row in iso_metrics[version])
                                    for k in ('tp','fp','fn')} for name in common_names}
        for counts in iso_totals[version].values():
            counts['precision']=counts['tp']/max(1,counts['tp']+counts['fp'])
            counts['recall']=counts['tp']/max(1,counts['tp']+counts['fn'])
            counts['f1']=2*counts['precision']*counts['recall']/max(1e-12,counts['precision']+counts['recall'])
        label_ids=sorted(evaluation_labels)
        matrix={str(r):{str(c):0 for c in [0,*label_ids]} for r in [0,*label_ids]}
        for row in iso_metrics[version]:
            for actual,cols in row['confusion_matrix'].items():
                for predicted,value in cols.items(): matrix[actual][predicted]+=value
        iso_matrices[version]=matrix
    for counts in [pole_totals]:
        counts['precision']=counts['tp']/max(1,counts['tp']+counts['fp'])
        counts['recall']=counts['tp']/max(1,counts['tp']+counts['fn'])
        counts['f1']=2*counts['precision']*counts['recall']/max(1e-12,counts['precision']+counts['recall'])
    summary={'images_processed':len(records),'pole_thresholds':{'score':args.pole_score_threshold,'nms_iou':args.pole_nms_iou,'match_iou':args.pole_match_iou},
      'insulator_thresholds':{'score':args.insulator_score_threshold,'mask_match_iou':args.mask_match_iou,'tile_size':int(iso_cfg['crop_size']),'overlap':args.tile_overlap},
      'pole_validation_images_scored':len(pole_metrics),'pole_totals':pole_totals,
      'insulator_validation_images_scored':{version:len(iso_metrics[version]) for version in ('new','old')},
      'insulator_models':{'new':{'model':args.insulator_model,'per_class_totals':iso_totals['new']},
                          'old':{'model':args.comparison_insulator_model,'per_class_totals':iso_totals['old']}},
      'insulator_confusion_matrices':iso_matrices,'elapsed_seconds':time.perf_counter()-total_started,'photos':all_photos}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pm=[[0,pole_totals['fp']],[pole_totals['fn'],pole_totals['tp']]]
    fig,ax=plt.subplots(figsize=(6,5)); ax.imshow(pm,cmap='Blues'); ax.set_xticks([0,1],labels=['background','GORA_SLUPA']); ax.set_yticks([0,1],labels=['background','GORA_SLUPA']); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual'); ax.set_title(f'Pole detection, score ≥ {args.pole_score_threshold}, match IoU ≥ {args.pole_match_iou}')
    for y in range(2):
        for x in range(2): ax.text(x,y,str(pm[y][x]),ha='center',va='center')
    fig.tight_layout(); fig.savefig(out/'pole_confusion_matrix.png',dpi=160); plt.close(fig)
    label_ids=sorted(evaluation_labels)
    ticklabels=['background']+[evaluation_labels[i] for i in label_ids]
    for version,title in (('new','New isolator model'),('old','Previous isolator model')):
        matrix=iso_matrices[version]
        vals=[[matrix[str(r)][str(c)] for c in [0,*label_ids]] for r in [0,*label_ids]]
        fig,ax=plt.subplots(figsize=(max(7,len(label_ids)+2),max(6,len(label_ids)+1)))
        ax.imshow(vals,cmap='Blues'); ax.set_xticks(range(len(ticklabels)),labels=ticklabels,rotation=35,ha='right'); ax.set_yticks(range(len(ticklabels)),labels=ticklabels); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual'); ax.set_title(f'{title}, score ≥ {args.insulator_score_threshold}, mask IoU ≥ {args.mask_match_iou}')
        for y in range(len(ticklabels)):
            for x in range(len(ticklabels)): ax.text(x,y,str(vals[y][x]),ha='center',va='center')
        fig.tight_layout(); fig.savefig(out/f'insulator_confusion_matrix_{version}.png',dpi=160); plt.close(fig)
    metric_names=['precision','recall','f1']; count_names=['tp','fp','fn']
    overall={version:{name:sum(iso_totals[version][label][name] for label in common_names)
                      for name in (*metric_names,*count_names)} for version in ('new','old')}
    for version in ('new','old'):
        c=overall[version]; c['precision']=c['tp']/max(1,c['tp']+c['fp']); c['recall']=c['tp']/max(1,c['tp']+c['fn'])
        c['f1']=2*c['precision']*c['recall']/max(1e-12,c['precision']+c['recall'])
    summary['insulator_overall_comparison']=overall
    (out/'two_stage_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    x=range(len(metric_names)); width=0.36
    axes[0].bar([i-width/2 for i in x],[overall['old'][name] for name in metric_names],width,label='Previous')
    axes[0].bar([i+width/2 for i in x],[overall['new'][name] for name in metric_names],width,label='New')
    axes[0].set_xticks(list(x),labels=metric_names); axes[0].set_ylim(0,1); axes[0].set_title('Validation quality'); axes[0].legend()
    x2=range(len(count_names))
    axes[1].bar([i-width/2 for i in x2],[overall['old'][name] for name in count_names],width,label='Previous')
    axes[1].bar([i+width/2 for i in x2],[overall['new'][name] for name in count_names],width,label='New')
    axes[1].set_xticks(list(x2),labels=count_names); axes[1].set_title('Object counts')
    fig.tight_layout(); fig.savefig(out/'insulator_model_comparison.png',dpi=160); plt.close(fig)
    print(f'TWO_STAGE_DONE out={args.out} pole={pole_totals} insulator_comparison={overall}',flush=True)


if __name__=='__main__': main()
