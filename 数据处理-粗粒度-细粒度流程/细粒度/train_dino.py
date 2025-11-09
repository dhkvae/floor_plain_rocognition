#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DINOv3-ViT-L/16 线性探测
增强：90°旋转+条件镜像 + 随机缩放
图片文件名即类别名
"""

import pathlib
import random
import joblib
import numpy as np
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms as T
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

# ----------- 参数 -----------
IMG_DIR    = Path(r"crop_legend")      # 放 22 张图
BUNDLE_OUT = "dinov3_90rot_mirror_scale_linear.pkl"
AUG_K      = 30
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------- 加载本地 DINOv3 -----------
REPO_DIR = pathlib.Path('/mnt/PublicStoreA/liuhongji/floor-plan-object-detection-main/dinov3-main')
dinoV3 = torch.hub.load(REPO_DIR,
                        'dinov3_vitl16',
                        source='local',
                        weights='/mnt/PublicStoreA/liuhongji/floor-plan-object-detection-main/dinov3-main/dinov3_weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth')
dinoV3.eval().to(DEVICE)

# ----------- 增强：90°旋转+条件镜像 + 随机缩放 -----------
def aug_90_mirror_scale(img):
    # 1. 90° 旋转
    angle = random.choice([0, 90, 180, 270])
    img = T.functional.rotate(img, angle)
    if angle in (90, 270):
        img = T.functional.hflip(img)

    # 2. 随机缩放（放大/缩小）
    scale = random.uniform(0.7, 1.3)          # 70% ~ 130%
    w, h = img.size
    new_size = int(min(w, h) * scale)
    img = T.functional.center_crop(img, new_size)
    return img

# 最终变换链
base_tf = T.Compose([
    T.Grayscale(num_output_channels=3),
    T.Resize((224, 224)),                     # 统一输入尺寸
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
])

# ----------- 特征提取 -----------
@torch.no_grad()
def aug_features(img_path, k=30):
    img = Image.open(img_path)
    feats = []
    for _ in range(k):
        aug_img = aug_90_mirror_scale(img)
        x = base_tf(aug_img).unsqueeze(0).to(DEVICE)
        cls_token = dinoV3(x)                 # (1, 1024)
        feats.append(cls_token.squeeze().cpu().numpy())
    return feats

# ----------- 主流程 -----------
paths = sorted(IMG_DIR.glob("*.*"))
label_encoder = LabelEncoder()
labels = [p.stem for p in paths]          # 文件名即标签
label_encoder.fit(labels)

X, y = [], []
for p in paths:
    cls_name = p.stem
    feats = aug_features(p, k=AUG_K)
    X.extend(feats)
    y.extend([cls_name] * len(feats))

y_idx = label_encoder.transform(y)
clf = LogisticRegression(max_iter=2000, C=5.0, multi_class="multinomial")
clf.fit(np.array(X), y_idx)

joblib.dump({"clf": clf, "label_encoder": label_encoder}, BUNDLE_OUT)
print("训练集准确率:", clf.score(np.array(X), y_idx))

# ----------- 推理函数 -----------
def predict(img_path, bundle_path=BUNDLE_OUT):
    bundle = joblib.load(bundle_path)
    clf, le = bundle["clf"], bundle["label_encoder"]
    feat = aug_features(img_path, k=1)[0]
    pred_id = clf.predict(feat.reshape(1, -1))[0]
    return le.inverse_transform([pred_id])[0]

# ----------- 示例 -----------
if __name__ == "__main__":
    # 单张测试
    test_img = Path("wall_legend/wall22.png")
    if test_img.exists():
        print("预测结果:", predict(test_img))