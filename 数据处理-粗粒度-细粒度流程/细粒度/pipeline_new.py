#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
5-class YOLOv8 滑动检测 + NMS + 可视化 + JSONL 输出
新增：wall 图例细分（LBP+NCC）→ 替换标签 + CSV 记录
"""
import cv2, json, csv, pathlib, numpy as np
from pathlib import Path
from ultralytics import YOLO
from datetime import datetime
import os    
# ---------------- 参数 ----------------
WEIGHTS   = 'runs/detect/train4/weights/best.pt'
PIC_DIR   = 'sino_pic'
VIS_DIR   = 'pic_labeled'
TILE      = 640
STRIDE    = TILE // 2
CONF_THRES = 0.1
IOU_THRES  = 0.1
FONT_SIZE  = 0.4
FONT_THICK = 1

CLASS_NAMES = ['column', 'door', 'sliding_door', 'wall', 'window']
DISPLAY_NAME = {2: 'door'}   # id=2 显示为 door
COLOR_MAP = {
    'column': (255, 0, 0),
    'door': (255, 144, 30),
    'wall': (50, 205, 50),
    'window': (200, 0, 200)
}
model = YOLO(WEIGHTS)

# ---------- 原函数 ----------
def time_str(): return datetime.now().strftime("%Y%m%d_%H%M%S")

def nms_by_class(dets, iou_thr=0.25):
    if len(dets) == 0: return np.empty((0, 6))
    dets = np.array(dets, dtype=float)
    final = []
    for cls_id in np.unique(dets[:, 5]):
        cls_dets = dets[dets[:, 5] == cls_id]
        boxes = cls_dets[:, :4].tolist()
        scores = cls_dets[:, 4].tolist()
        keep = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=0.0, nms_threshold=iou_thr)
        if len(keep) > 0: final.append(cls_dets[keep.flatten()])
    return np.vstack(final) if final else np.empty((0, 6))

def slide_detect(img):
    H, W = img.shape[:2]
    all_dets = []
    for cls_id in range(len(CLASS_NAMES)):
        cls_boxes = []
        for y0 in range(0, H - TILE + 1, STRIDE):
            for x0 in range(0, W - TILE + 1, STRIDE):
                tile = img[y0:y0 + TILE, x0:x0 + TILE]
                results = model(tile, conf=CONF_THRES, iou=IOU_THRES, verbose=False, classes=[cls_id])[0]
                for box in results.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                    conf = box.conf[0].item()
                    cls_boxes.append([x0 + x1, y0 + y1, x0 + x2, y0 + y2, conf, cls_id])
        if cls_boxes:
            cls_boxes = nms_by_class(np.array(cls_boxes, dtype=float), IOU_THRES)
            all_dets.extend(cls_boxes.tolist())
    return np.array(all_dets, dtype=float)

def append_jsonl(dets, img_path, H, W, jsonl_path):
    shapes = []
    for x1, y1, x2, y2, conf, cls_id in dets:
        cls_id = int(cls_id)                      # ← 强制转 int
        label = DISPLAY_NAME.get(cls_id, CLASS_NAMES[cls_id])
        shapes.append({
            "label": label,
            "points": [[round(float(x1), 2), round(float(y1), 2)],
                       [round(float(x2), 2), round(float(y2), 2)]],
            "confidence_score": round(float(conf), 4),
            "group_id": None,
            "shape_type": "rectangle",
            "flags": {}
        })
    row = {"shapes": shapes, "imagePath": Path(img_path).name,
           "imageData": None, "imageHeight": H, "imageWidth": W}
    with open(jsonl_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
def vis_one(img, dets, save_path):
    for x1, y1, x2, y2, conf, cls_id in dets:
        cls_id = int(cls_id)                      # ← 强制转 int
        label = DISPLAY_NAME.get(cls_id, CLASS_NAMES[cls_id])
        color = COLOR_MAP.get(label, (255, 255, 255))
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{label} {conf:.2f}", (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, FONT_SIZE, color, FONT_THICK)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode('.jpg', img)[1].tofile(str(save_path))

# ==================== 新增：wall 细分工具 ====================
def imread_gray(p): return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)

def lbp_hist(img):
    lbp = cv2.xfeatures2d.LBP_create(radius=1, npoints=8)
    h = lbp.compute(img).flatten()
    return h / (h.sum() + 1e-7)

def similarity(tpl, patch):
    ncc = cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED)[0, 0]
    lbp_sim = np.minimum(lbp_hist(tpl), lbp_hist(patch)).sum()
    return 0.7 * ncc + 0.3 * lbp_sim

def parse_rect(p):  # [[x1,y1],[x2,y2]] -> x1,y1,x2,y2
    xs, ys = zip(*p)
    return min(xs), min(ys), max(xs), max(ys)

def classify_wall_patch(patch, legends):
    """返回最像的图例标签和分数"""
    best_lbl, best_sc = max(
        ((lbl, similarity(tpl, patch)) for lbl, tpl in legends.items()
         if tpl.shape[0] <= patch.shape[0] and tpl.shape[1] <= patch.shape[1]),
        key=lambda x: x[1],
        default=(None, -1)
    )
    print(f"[INFO]  label={best_lbl}  score={best_sc:.3f}")
    return best_lbl, best_sc

def process_wall_shapes(row, legends):

    img = imread_gray(Path('sino_pic') / row['imagePath'])
    if img is None:
        raise FileNotFoundError(row['imagePath'])
    H, W = img.shape
    for shape in row['shapes']:
        if shape['label'] != 'wall':
            continue
        x1, y1, x2, y2 = map(int, parse_rect(shape['points']))
        x1, x2 = max(0, x1), min(W, x2)
        y1, y2 = max(0, y1), min(H, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        patch = img[y1:y2, x1:x2]

        # **** 实时打印对比信息 ****
        print(f"[对比] {row['imagePath']}  wall_rect=({x1},{y1},{x2},{y2})  ", end='')
        best_lbl, best_sc = classify_wall_patch(patch, legends)
        if best_lbl is None:
            best_lbl = 'wall1'
            best_sc = -1.0
        
        shape['label'] = best_lbl

# ==================== 主流程（仅末尾加调用） ====================
def main():
    # 1. 加载图例
    legends = {p.stem: imread_gray(p) for p in Path('wall_legend').glob('wall*.png')}
    print(f'[INFO] loaded {len(legends)} wall legends')

    # 2. 打开输出文件
    csv_w = csv.writer(open('result.csv', 'w', newline='', encoding='utf-8'))
    csv_w.writerow(['imagePath', 'wall_id', 'old_label', 'new_label', 'score'])
    out_f = open('new_anno.jsonl', 'w', encoding='utf-8')

    # 3. 原检测流程
    img_paths = [p for p in Path('sino_pic').iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}]
    ts = time_str()
    jsonl_path = f'result_{ts}.jsonl'
    for img_path in img_paths:
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        dets = slide_detect(img)
        append_jsonl(dets, img_path, img.shape[0], img.shape[1], jsonl_path)
        vis_path = Path('pic_labeled') / f"{img_path.stem}_{ts}.jpg"
        vis_one(img.copy(), dets, vis_path)

    # 4. 新增：wall 细分处理（立即写回）
    print('[INFO] processing wall subdivision...')
    base_name = pathlib.Path(jsonl_path).stem
    jsonl_path_match = f'{base_name}_match.jsonl'
    with open(jsonl_path, 'r', encoding='utf-8') as f_in, \
        open(jsonl_path_match, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            row = json.loads(line)
            process_wall_shapes(row, legends)   # 内部替换
            f_out.write(json.dumps(row, ensure_ascii=False) + '\n')

    print('✅ 全部完成！CSV → result.csv   新 JSONL → ',jsonl_path_match)

if __name__ == '__main__':
    main()