
import cv2, json, numpy as np
from pathlib import Path
from ultralytics import YOLO
from datetime import datetime   

# ---------------- 配置 ----------------
WEIGHTS      = 'runs/detect/train3/weights/best.pt'
PIC_DIR      = 'sino_pic'
VIS_DIR      = 'pic_labeled'
TILE         = 640
STRIDE       = TILE // 2 #滑动窗口
CONF_THRES   = 0.15
IOU_THRES    = 0.5
FONT_SIZE    = 0.4
FONT_THICK   = 1

ORIGIN_NAMES = ['Column', 'Curtain Wall', 'Dimension', 'Door',
                'Railing', 'Sliding Door', 'Stair Case', 'Wall', 'Window']
MERGE_MAP    = {0: 0, 1: 1, 7: 1, 3: 2, 5: 2, 8: 3}
KEEP_IDS   = set(MERGE_MAP.keys())
CLASS_NAMES= ['column', 'wall', 'door', 'window']
COLOR_MAP  = {
    'column': (255, 0, 0),
    'wall': (50, 205, 50),
    'door': (255, 144, 30),
    'window': (200, 0, 200)
}

model = YOLO(WEIGHTS)

# ==================== 时间戳工具 ====================
def time_str():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

# ==================== JSONL 构造 & 写入 ====================
def append_jsonl(dets, img_path, H, W, jsonl_path):
    shapes = [
        {
            "label": CLASS_NAMES[int(cls_id)],
            "points": [[round(float(x1), 2), round(float(y1), 2)],
                       [round(float(x2), 2), round(float(y2), 2)]],
            "confidence_score": round(float(conf), 4),
            "group_id": None,
            "shape_type": "rectangle",
            "flags": {}
        }
        for x1, y1, x2, y2, conf, cls_id in dets
    ]

    row = {
        "shapes": shapes,
        "imagePath": Path(img_path).name,
        "imageData": None,
        "imageHeight": H,
        "imageWidth": W
    }
    
    with open(jsonl_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')


def slide_detect(img):
    """
    逐类检测：9 类原 ID 依次跑模型 → 全部结束后统一合并成 4 类
    返回: [[x1,y1,x2,y2,conf,new_cls_id], ...]  new_cls_id ∈ {0,1,2,3}
    """
    H, W = img.shape[:2]
    # 暂存 9 类原 ID 的框
    raw_dets = [[] for _ in range(len(ORIGIN_NAMES))]   # 下标 = orig_id

    for y0 in range(0, H - TILE + 1, STRIDE):
        for x0 in range(0, W - TILE + 1, STRIDE):
            tile = img[y0:y0 + TILE, x0:x0 + TILE]

            # 依次检测 9 类原 ID
            for orig_id in range(len(ORIGIN_NAMES)):
                results = model(tile,
                                conf=CONF_THRES,
                                iou=IOU_THRES,
                                verbose=False,
                                classes=[orig_id])[0]

                for box in results.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                    conf = box.conf[0].item()
                    # 先按原 ID 存起来
                    raw_dets[orig_id].append([x0 + x1, y0 + y1, x0 + x2, y0 + y2, conf])

    # 9 类全部跑完 → 统一合并成 4 类
    all_dets = []
    for orig_id, boxes in enumerate(raw_dets):
        if orig_id not in MERGE_MAP:          # 丢弃不想要的类
            continue
        new_id = MERGE_MAP[orig_id]           # 映射到 0/1/2/3
        for x1, y1, x2, y2, conf in boxes:
            all_dets.append([x1, y1, x2, y2, conf, new_id])

    return all_dets
    
def nms_by_class(dets, iou_thr=0.5):
    """
    dets: [[x1, y1, x2, y2, conf, cls_id], ...]  ndarray or list
    返回: ndarray 形状 (N, 6)  每行 [x1,y1,x2,y2,conf,cls_id]
    仅同类内部做 NMS，异类不合并
    """
    if len(dets) == 0:
        return np.empty((0, 6))

    dets = np.array(dets, dtype=float)
    final = []

    # 按类别分组
    for cls_id in np.unique(dets[:, 5]):
        cls_dets = dets[dets[:, 5] == cls_id]          # 同类
        boxes = cls_dets[:, :4].tolist()
        scores = cls_dets[:, 4].tolist()
    
        # 同类内部 NMS
        keep = cv2.dnn.NMSBoxes(boxes, scores,
                                score_threshold=0.0,
                                nms_threshold=iou_thr)
        if len(keep) == 0:
            continue
        kept = cls_dets[keep.flatten()]   # (K,6)

        # 2. 同朝向 + 近距合并
        gap_thr=5
        K = len(kept)
        used = np.zeros(K, bool)

        # 提前算朝向
        wh = kept[:, 2] - kept[:, 0] , kept[:, 3] - kept[:, 1]   # w,h
        aspect = wh[0] / (wh[1] + 1e-6)                         # w/h

        for i in range(K):
            if used[i]: continue
            x1, y1, x2, y2, conf = kept[i, :5]
            w1, h1 = wh[0][i], wh[1][i]
            is_hor_i = w1 > h1          # 横向

            merge_idx = [i]
            for j in range(i+1, K):
                if used[j]: continue
                a, b, c, d = kept[j, :4]
                w2, h2 = wh[0][j], wh[1][j]
                is_hor_j = w2 > h2
                if is_hor_i != is_hor_j:          # 朝向不同直接跳过
                    continue

                # 最近边缘距离（含 gap_thr）
                dx = max(0, max(x1, a) - min(x2, c))   # 水平间距
                dy = max(0, max(y1, b) - min(y2, d))   # 垂直间距
                if dx <= gap_thr and dy <= gap_thr:    # 两方向都近
                    merge_idx.append(j)

            # 并集 + 最大置信度
            xx1 = kept[merge_idx, 0].min()
            yy1 = kept[merge_idx, 1].min()
            xx2 = kept[merge_idx, 2].max()
            yy2 = kept[merge_idx, 3].max()
            cconf = kept[merge_idx, 4].max()
            used[merge_idx] = True
            final.append([xx1, yy1, xx2, yy2, cconf, cls_id])

    return np.vstack(final) if final else np.empty((0, 6))
    #     if len(keep) > 0:
    #         final.append(cls_dets[keep.flatten()])

    # return np.vstack(final) if final else np.empty((0, 6))
def vis_one(img, dets, save_path):
    for x1, y1, x2, y2, conf, cls_id in dets:
        label = CLASS_NAMES[int(cls_id)]
        color = COLOR_MAP.get(label, (255, 255, 255))
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf:.2f}"
        cv2.putText(img, text, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    FONT_SIZE, color, FONT_THICK)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode('.jpg', img)[1].tofile(str(save_path))

# ==================== 主流程 ====================
def main():
    img_paths = [p for p in Path(PIC_DIR).iterdir()
                 if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}]

    # 统一时间戳（整批只用一次）
    ts = time_str()
    jsonl_path = f'result_{ts}.jsonl'

    for img_path in img_paths:
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        H, W = img.shape[:2]

        dets = slide_detect(img)
        #不滑动窗口，就不用合并了。
        dets = nms_by_class(dets, iou_thr=0.9)

        # 写入 JSONL
        append_jsonl(dets, img_path, H, W, jsonl_path)

        # 可视化图片也加时间戳
        vis_name = f"{img_path.stem}_{ts}.jpg"
        vis_path = Path(VIS_DIR) / vis_name
        vis_one(img.copy(), dets, vis_path)

    print(f'全部完成！JSONL → {jsonl_path} ，可视化 → {VIS_DIR}/')

if __name__ == '__main__':
    main()