import argparse
import os
import pathlib
import cv2
import json
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import torch
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- 配置1：检测参数 ----------------
WEIGHTS = 'weights/best.pt'
TILE = 640
STRIDE = TILE // 2
CONF_THRES = 0.15
IOU_THRES = 0.5

ORIGIN_NAMES = ['Column', 'Curtain Wall', 'Dimension', 'Door',
                'Railing', 'Sliding Door', 'Stair Case', 'Wall', 'Window']
MERGE_MAP = {0: 0, 1: 1, 7: 1, 3: 2, 5: 2, 8: 3}
CLASS_NAMES = ['column', 'wall', 'door', 'window']

# ---------------- 配置2：细粒度分类参数 ----------------
LEGEND_DIR = 'wall_legend'
DEFAULT_CLS = 'wall1'
PATCH_SIZE = 224
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==================== 时间戳工具 ====================
def time_str():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

# ==================== JSONL 写入 ====================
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
        "imagePath": pathlib.Path(img_path).name,
        "imageData": None,
        "imageHeight": H,
        "imageWidth": W
    }
    with open(jsonl_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')

# ==================== 检测：滑窗 + YOLO ====================
# 全局缓存 YOLO 模型（只加载一次）
_yolo_model = None

def get_yolo_model():
    global _yolo_model
    if _yolo_model is None:
        print("正在加载 YOLO 模型...")
        _yolo_model = YOLO(WEIGHTS)
    return _yolo_model

def slide_detect(img):
    model = get_yolo_model()
    H, W = img.shape[:2]
    raw_dets = [[] for _ in range(len(ORIGIN_NAMES))]

    for y0 in range(0, H - TILE + 1, STRIDE):
        for x0 in range(0, W - TILE + 1, STRIDE):
            tile = img[y0:y0 + TILE, x0:x0 + TILE]
            for orig_id in range(len(ORIGIN_NAMES)):
                results = model(tile, conf=CONF_THRES, iou=IOU_THRES, verbose=False, classes=[orig_id])[0]
                for box in results.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                    conf = box.conf[0].item()
                    raw_dets[orig_id].append([x0 + x1, y0 + y1, x0 + x2, y0 + y2, conf])

    all_dets = []
    for orig_id, boxes in enumerate(raw_dets):
        if orig_id not in MERGE_MAP:
            continue
        new_id = MERGE_MAP[orig_id]
        for box in boxes:
            all_dets.append(box + [new_id])  # [x1,y1,x2,y2,conf] + [cls_id]
    return all_dets

# ==================== 检测后处理：NMS + 连接相邻框 ====================
def nms_by_class(dets, iou_thr=0.5):
    if len(dets) == 0:
        return np.empty((0, 6))
    dets = np.array(dets)
    final = []

    for cls_id in np.unique(dets[:, 5]):
        cls_dets = dets[dets[:, 5] == cls_id]
        boxes = cls_dets[:, :4].tolist()
        scores = cls_dets[:, 4].tolist()
        keep = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=0.0, nms_threshold=iou_thr)
        if len(keep) == 0:
            continue
        kept = cls_dets[keep.flatten()]

        gap_thr = 5
        K = len(kept)
        used = np.zeros(K, bool)
        wh = kept[:, 2] - kept[:, 0], kept[:, 3] - kept[:, 1]  # w, h
        for i in range(K):
            if used[i]:
                continue
            x1, y1, x2, y2, conf = kept[i, :5]
            w1, h1 = wh[0][i], wh[1][i]
            is_hor_i = w1 > h1
            merge_idx = [i]
            for j in range(i + 1, K):
                if used[j]:
                    continue
                a, b, c, d = kept[j, :4]
                w2, h2 = wh[0][j], wh[1][j]
                is_hor_j = w2 > h2
                if is_hor_i != is_hor_j:
                    continue
                dx = max(0, max(x1, a) - min(x2, c))
                dy = max(0, max(y1, b) - min(y2, d))
                if dx <= gap_thr and dy <= gap_thr:
                    merge_idx.append(j)
            xx1 = kept[merge_idx, 0].min()
            yy1 = kept[merge_idx, 1].min()
            xx2 = kept[merge_idx, 2].max()
            yy2 = kept[merge_idx, 3].max()
            cconf = kept[merge_idx, 4].max()
            used[merge_idx] = True
            final.append([xx1, yy1, xx2, yy2, cconf, cls_id])
    return np.vstack(final) if final else np.empty((0, 6))

# ==================== 细粒度分类：DINOv3 + 图例匹配 ====================
def pad_square_then_resize(img):
    h, w = (img.shape[-2:] if isinstance(img, torch.Tensor) else img.size[::-1])
    side = max(h, w)
    pad_h = (side - h) // 2
    pad_w = (side - w) // 2
    pad = [pad_w, pad_h, side - w - pad_w, side - h - pad_h]
    img = T.Pad(pad, fill=0)(img)
    img = T.Resize((PATCH_SIZE, PATCH_SIZE), interpolation=T.InterpolationMode.BILINEAR)(img)
    return img

@torch.no_grad()
def extract_feature(img_gray, model, transform):
    img_rgb = Image.fromarray(cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB))
    tensor = transform(img_rgb).unsqueeze(0).to(DEVICE)
    feat = model(tensor)
    feat = torch.nn.functional.normalize(feat, p=2, dim=1)
    return feat.cpu().numpy().flatten()

@torch.no_grad()
def build_legend_vectors():
    print("正在加载 DINOv3 模型并构建图例库...")
    REPO_DIR = pathlib.Path('utils/dinov3-main')
    model = torch.hub.load(REPO_DIR, 'dinov3_vitl16', source='local',
                           weights='weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth')
    model = model.to(DEVICE).eval()

    transform = T.Compose([
        pad_square_then_resize,
        T.Resize((PATCH_SIZE, PATCH_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    legend_vec = {}
    for p in pathlib.Path(LEGEND_DIR).glob('wall*.png'):
        name = p.stem
        img0 = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img0 is None:
            continue
        img90 = cv2.flip(cv2.rotate(img0, cv2.ROTATE_90_CLOCKWISE), 1)
        v0 = extract_feature(img0, model, transform)
        v90 = extract_feature(img90, model, transform)
        legend_vec[name] = [v0, v90]
    return legend_vec, model, transform  # 返回向量、模型和transform

@torch.no_grad()
def classify_wall_region(patch, legend_cache):
    if min(patch.shape) < 5:
        return DEFAULT_CLS
    patch = cv2.resize(patch, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)
    patch_feat = extract_feature(patch, legend_cache['model'], legend_cache['transform'])

    best_name, best_sim = None, -1
    for name, vecs in legend_cache['vectors'].items():
        for v in vecs:
            sim = cosine_similarity(patch_feat.reshape(1, -1), v.reshape(1, -1))[0, 0]
            if sim > best_sim:
                best_sim, best_name = sim, name
    return best_name or DEFAULT_CLS

def postprocess(input_path, detect_jsonl):
    print("开始细粒度分类...")
    # 使用pathlib正确生成输出路径
    detect_path = pathlib.Path(detect_jsonl)
    final_jsonl = detect_path.with_name(detect_path.name.replace('detect', 'final'))
    final_jsonl.parent.mkdir(parents=True, exist_ok=True)  # 确保输出目录存在

    # 获取图例向量、模型和transform
    legend_vectors, model, transform = build_legend_vectors()

    # 构建缓存字典
    legend_cache = {
        'vectors': legend_vectors,
        'model': model,
        'transform': transform
    }

    with open(final_jsonl, 'w', encoding='utf-8') as out_f:
        for line in tqdm(open(detect_jsonl, encoding='utf-8'), desc='Processing'):
            row = json.loads(line)
            img_path = pathlib.Path(input_path) / row['imagePath']
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            H, W = img.shape

            for shape in row['shapes']:
                if shape['label'] != 'wall':
                    continue
                pts = shape['points']
                x1 = max(0, int(min(p[0] for p in pts)) - 2)
                y1 = max(0, int(min(p[1] for p in pts)) - 2)
                x2 = min(W, int(max(p[0] for p in pts)) + 2)
                y2 = min(H, int(max(p[1] for p in pts)) + 2)
                patch = img[y1:y2, x1:x2]

                pred_label = classify_wall_region(patch, legend_cache)
                shape['label'] = pred_label

            out_f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f"细粒度分类完成，结果保存至: {final_jsonl}")
# ==================== 预测 ====================
def predict(input_path, output_path):
    print(f"输入路径: {input_path}")
    print(f"输出路径: {output_path}")

    input_dir = pathlib.Path(input_path)
    output_dir = pathlib.Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    img_paths = [p for p in input_dir.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
    if not img_paths:
        print("警告：输入目录中没有找到图像文件！")
        return

    ts = time_str()
    detect_file = output_dir / f"result_detect_{ts}.jsonl"

    # ---目标检测 ---
    for img_path in img_paths:
        print(f"正在处理图像: {img_path.name}")
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"无法读取图像: {img_path}")
            continue
        H, W = img.shape[:2]
        dets = slide_detect(img)
        dets = nms_by_class(dets, iou_thr=0.9)
        append_jsonl(dets, img_path, H, W, detect_file)

    # ---细粒度分类 ---
    postprocess(input_path, str(detect_file))

    print("所有处理完成！")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_path', type=str, required=True, help='输入图像文件夹路径')
    parser.add_argument('--output_path', type=str, required=True, help='输出结果文件夹路径')
    args = parser.parse_args()
    predict(args.input_path, args.output_path)