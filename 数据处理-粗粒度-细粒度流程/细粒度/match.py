#!/usr/bin/env python3
# wall_match_vec.py  —— 向量比距离版
import json, pathlib, cv2, numpy as np, torch
import torchvision.transforms as T
from tqdm import tqdm
# from sklearn.metrics.pairwise import cosine_distances
from sklearn.metrics.pairwise import cosine_similarity
import timm
import joblib
from PIL import Image

JSONL      = 'result_20251017_202152.jsonl'
IMG_DIR    = 'sino_pic'
LEGEND_DIR = 'crop_legend'
OUT_JSONL  = JSONL.replace('.jsonl', '_match.jsonl')
DEFAULT_CLS = 'wall1'
PATCH_SIZE = 196
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

REPO_DIR = pathlib.Path('/mnt/PublicStoreA/liuhongji/floor-plan-object-detection-main/dinov3-main')
dinoV3 = torch.hub.load(REPO_DIR, 'dinov3_vitl16', source='local', weights='/mnt/PublicStoreA/liuhongji/floor-plan-object-detection-main/dinov3-main/dinov3_weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth')
dinoV3 = dinoV3.to(DEVICE) 

# ---------- 三模型 ----------

models = {
    'dinoV3': dinoV3.eval(),
    #'cnxSoup': timm.create_model('convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384', pretrained=True, num_classes=0).to(DEVICE).eval(),
  #  'evaL':    timm.create_model('eva_large_patch14_196.in22k_ft_in22k_in1k',              pretrained=True, num_classes=0).to(DEVICE).eval(),
   # 'eva02':   timm.create_model('eva02_large_patch14_448.mim_in22k_ft_in1k',              pretrained=True, num_classes=0).to(DEVICE).eval(),
}
MODEL_NAMES = list(models.keys())

PATCH_SIZE_MAP = {
    'dinoV3': 224,   # DINOv3 ViT-S/16
   #  'cnxSoup': 384,   # ConvNeXt-Large Soup
     #'evaL':    196,   # EVA-Large
   #  'eva02':   448,   # EVA-02 Large
}

def pad_square_then_resize(img):
    """
    1. 居中填充成正方形（边长 = max(h,w)）
    2. 再放大到 196×196（不拉伸）
    img: PIL Image 或 Tensor (C,H,W)
    """
    h, w = (img.shape[-2:] if isinstance(img, torch.Tensor) else img.size[::-1])
    side = max(h, w)                       # 正方形边长
    pad_h = (side - h) // 2
    pad_w = (side - w) // 2
    # 若奇数边长，多出的 1 像素放在右侧/下侧
    pad = [pad_w, pad_h, side - w - pad_w, side - h - pad_h]
    img = T.Pad(pad, fill=0)(img)          # ① 居中填充成正方形
    img = T.Resize((PATCH_SIZE, PATCH_SIZE), interpolation=T.InterpolationMode.BILINEAR)(img)  # ② 放大到 196×196
    return img
TRANSFORMS = {
    'dinoV3':  T.Compose([T.ToPILImage(),pad_square_then_resize, T.Resize((PATCH_SIZE_MAP['dinoV3'], PATCH_SIZE_MAP['dinoV3'])), T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]),
  #  'cnxSoup': T.Compose([T.ToPILImage(),pad_square_then_resize, T.Resize((PATCH_SIZE_MAP['cnxSoup'], PATCH_SIZE_MAP['cnxSoup'])), T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]),
     #'evaL':    T.Compose([T.ToPILImage(),pad_square_then_resize, T.Resize((PATCH_SIZE_MAP['evaL'], PATCH_SIZE_MAP['evaL'])), T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]),
    # 'eva02':   T.Compose([T.ToPILImage(), pad_square_then_resize,T.Resize((PATCH_SIZE_MAP['eva02'], PATCH_SIZE_MAP['eva02'])), T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]),
}
# transform = T.Compose([
#     T.ToPILImage(),
#     #T.Resize((PATCH_SIZE, PATCH_SIZE)),
#     pad_square_then_resize,

#     T.ToTensor(),
#     T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
# ])

@torch.no_grad()
def extract(img_gray,model_name):
    """输入灰度图→dict{'eff':vec, 'rep':vec, 'cnx':vec} 已L2归一化"""
    img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    ten = TRANSFORMS[model_name](img_rgb).unsqueeze(0).to(DEVICE)
    model = models[model_name] 
    vec = model(ten)
    vec = torch.nn.functional.normalize(vec, p=2, dim=1)
    return vec.cpu().numpy().flatten()
    #return {k: torch.nn.functional.normalize(m(ten), p=2, dim=1).cpu().numpy().flatten()
    #        for k, m in models.items()}
    # with torch.no_grad():
    #     out = models(ten)                # 这里 out 可能是 tensor 或 namedtuple
    # # 假设你想用最后一层 feature 向量
    # vec = torch.nn.functional.normalize(out, p=2, dim=1)
    # return vec.cpu().numpy().flatten()
# ---------- 图例向量库 ----------


# ---------- 距离集成 ----------
# def distance(feat_dict, legend_dict):

#     return np.mean([cosine_distances(feat_dict[k].reshape(1, -1),
#                                      legend_dict[k].reshape(1, -1))[0, 0]
#                     for k in models])
def pad_resize(img, target_size=196):
    """
    保持原比例，居中填充到正方形，再 resize 到目标尺寸
    img: 单通道灰度图 or 三通道图
    target_size: 输出边长
    """
    h, w = img.shape[:2]
    # 1. 计算填充边
    if h > w:
        pad = (h - w) // 2
        img = cv2.copyMakeBorder(img, 0, 0, pad, pad, cv2.BORDER_CONSTANT, value=0)
    elif w > h:
        pad = (w - h) // 2
        img = cv2.copyMakeBorder(img, pad, pad, 0, 0, cv2.BORDER_CONSTANT, value=0)
    # 2. resize 到目标尺寸
    return cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)

def classify(patch,model_name):
    if min(patch.shape) < 5:
        return DEFAULT_CLS
    #patch = cv2.resize(patch, (PATCH_SIZE, PATCH_SIZE))
    patch = pad_resize(patch,PATCH_SIZE)
    f_patch = extract(patch,model_name)
    scores = []
    for p in pathlib.Path(LEGEND_DIR).glob('wall*.png'):
        name = p.stem
        img0 = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        img90 = cv2.flip(cv2.rotate(img0, cv2.ROTATE_90_CLOCKWISE), 1)

        for tag, img in [('0', img0), ('90', img90)]:
            v_leg = extract(img, model_name)
            sim = cosine_similarity(f_patch.reshape(1, -1),
                                    v_leg.reshape(1, -1))[0, 0]
            scores.append((sim, name))   
    if not scores:                      
        return DEFAULT_CLS
    best_pair = max(scores, key=lambda x: x[0])
    return best_pair[1]                 

from datetime import datetime
# ---------- 加载一次即可 ----------
bundle = joblib.load('dinov3_90rot_mirror_scale_linear.pkl')
clf        = bundle['clf']
le         = bundle['label_encoder']
# DINOv3 模型前面已经加载为 dinoV3（全局变量）

# ---------- 与训练时一致的预处理 ----------
infer_tf = T.Compose([
    T.Grayscale(num_output_channels=3),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@torch.no_grad()
def classify_crop(crop_np):
    """
    输入：OpenCV 格式 BGR numpy 数组
    输出：字符串标签
    """
    # 1. 非空检查
    if crop_np.size == 0:
        return 'empty_crop'

    # 2. 保证 uint8
    if crop_np.dtype != np.uint8:
        crop_np = crop_np.astype(np.uint8)

    # 3. 通道处理
    if crop_np.ndim == 2:                 # (H,W) 灰度
        crop_pil = Image.fromarray(crop_np, mode='L').convert('RGB')
    elif crop_np.ndim == 3:
        if crop_np.shape[2] == 1:         # (H,W,1)
            crop_pil = Image.fromarray(crop_np[:,:,0], mode='L').convert('RGB')
        elif crop_np.shape[2] == 3:       # (H,W,3) BGR
            crop_pil = Image.fromarray(crop_np[:,:,::-1])  # BGR→RGB，自动 mode='RGB'
        else:
            return 'invalid_channels'
    else:
        return 'invalid_dim'

    # 4. 推理
    x = infer_tf(crop_pil).unsqueeze(0).to(DEVICE)
    feat = dinoV3(x).squeeze().cpu().numpy()
    lbl_idx = clf.predict(feat.reshape(1, -1))[0]
    return le.inverse_transform([lbl_idx])[0]
# ---------- 主流程 ----------
def main():
    out_f = open(OUT_JSONL, 'w', encoding='utf-8')
    for line in tqdm(open(JSONL, encoding='utf-8'), desc='matching'):
        row = json.loads(line)
        img = cv2.imread(str(pathlib.Path(IMG_DIR) / row['imagePath']), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        H, W = img.shape
        for shape in row['shapes']:
            if shape['label'] != 'wall': continue
            pts = shape['points']
            x1, y1, x2, y2 = map(int, [min([p[0] for p in pts]), min([p[1] for p in pts]),
                                       max([p[0] for p in pts]), max([p[1] for p in pts])])
            x1 = max(0, x1 - 2); y1 = max(0, y1 - 2)
            x2 = min(W, x2 + 2); y2 = min(H, y2 + 2)
            
            preds = []
            for model_name in MODEL_NAMES:               
                preds.append(classify(img[y1:y2, x1:x2], model_name))
            max_lbl, max_cnt = None, 0
            for lbl in preds:               # 顺序遍历，平局自然留第一个
                cnt = preds.count(lbl)
                if cnt > max_cnt:
                    max_cnt, max_lbl = cnt, lbl
            shape['label'] = max_lbl
            # crop = img[y1:y2, x1:x2]
            # shape['label'] = classify_crop(crop)
        out_f.write(json.dumps(row, ensure_ascii=False) + '\n')
    out_f.close()
    print('done ->', OUT_JSONL)

    # 深色固定色盘（BGR）——无黄/白
    DARK_COLORS = {
        'column': (0, 127, 255),   # 橙
        'wall1': (0, 100, 200),    # 深蓝
        'wall3': (0, 255, 255),    # 青
        'wall6': (255, 0, 255),    # 洋红
        'wall22': (128, 128, 0),   # 橄榄绿
        'door': (255, 144, 30),    # 橙黄
        'window': (200, 0, 200),   # 紫
        'sliding_door': (255, 0, 255),  # 洋红
    }
    DEFAULT_COLOR = (0, 0, 139)   # 深红兜底
    FONT_SIZE  = 1.2
    FONT_THICK = 2
    BOX_THICK  = 2

    def get_color(label):
        return DARK_COLORS.get(label.lower(), DEFAULT_COLOR)

    # 追加画图
    OUT_VIS_DIR = 'vis_dark'      # 输出目录
    pathlib.Path(OUT_VIS_DIR).mkdir(exist_ok=True)

    with tqdm(open(OUT_JSONL, 'r', encoding='utf-8'), desc='drawing') as f_in:
        for line in f_in:
            row = json.loads(line)
            img_path = pathlib.Path('sino_pic') / row['imagePath']
            img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None: continue

            # 仅框线 + 深文字
            for shape in row.get('shapes', []):
                label = shape['label'].lower()
                pts = shape['points']
                x1, y1, x2, y2 = map(int, [min([p[0] for p in pts]), min([p[1] for p in pts]),
                                        max([p[0] for p in pts]), max([p[1] for p in pts])])
                color = get_color(label)

                # 仅框线（无填充）
                cv2.rectangle(img, (x1, y1), (x2, y2), color, BOX_THICK)
                # 深文字
                cv2.putText(img, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                            FONT_SIZE, color, FONT_THICK)

            # 文件名 = 原图名 + "_vis.jpg"
            base_name = pathlib.Path(row['imagePath']).stem
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_file = pathlib.Path(OUT_VIS_DIR) / f"{base_name}_{timestamp}_vis.jpg"
            
            cv2.imencode('.jpg', img)[1].tofile(str(out_file))

    print(f'[OK] 全部完成 → {OUT_VIS_DIR}/')
if __name__ == '__main__':
    main()