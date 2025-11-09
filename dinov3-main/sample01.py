# from transformers import pipeline
# from transformers.image_utils import load_image

# url = "./image01.jpeg"

# image = load_image(url)

# feature_extractor = pipeline(
#     model="./models/facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
#     task="image-feature-extraction",
# )
# features = feature_extractor(image)
# print(features)
import pathlib
import torch
from torchvision import transforms as T
import cv2
import torch,  numpy as np

transform = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),           # DINOv3 默认输入
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
REPO_DIR = pathlib.Path('/mnt/PublicStoreA/liuhongji/floor-plan-object-detection-main/dinov3-main')
# LOCAL_DIR = pathlib.Path('./weights/dinov3_vits16')
#dinov3_vitb16 = torch.hub.load(REPO_DIR, 'dinov3_vitb16', source='local', weights='/mnt/PublicStoreA/liuhongji/floor-plan-object-detection-main/weights/dinov3_vits16/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth')
dinov3_vitb16 = torch.hub.load(REPO_DIR, 'dinov3_vitb16', source='local', weights='/mnt/PublicStoreA/liuhongji/floor-plan-object-detection-main/dinov3-main/dinov3_weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth')
def extract_feat(img_gray):
    img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    tensor = transform(img_rgb).unsqueeze(0)
    with torch.no_grad():
        feat = dinov3_vitb16(tensor).cpu().numpy().flatten()
    return feat / np.linalg.norm(feat)   # L2 归一化
patch = cv2.imread('/mnt/PublicStoreA/liuhongji/floor-plan-object-detection-main/dinov3-main/wall1.png', cv2.IMREAD_GRAYSCALE)
vec = extract_feat(patch)   # (768,) 归一化特征向量
print(vec)

# import transformers
# from transformers import AutoImageProcessor, AutoModel

# 加载处理器与模型
# from transformers import AutoModel
# model = AutoModel.from_pretrained("/dinov3_weights/dinov2_vitb14_pretrain.pth", local_files_only=True)
# processor = AutoImageProcessor.from_pretrained("facebook/dinov3-vit-large")
# model = AutoModel.from_pretrained(
# "facebook/dinov3-vit-large",
# local_files_only=True, # 使用本地权重
# cache_dir="./dinov3_weights" # 指定本地缓存目录
# ) # 从官方仓库导入模型定义
# pretrained_model_name =os.path.abspath("E:\dinov3\model\dinov3-vitl16-pretrain-lvd1689m")
# processor = AutoImageProcessor.from_pretrained(pretrained_model_name)
# model = AutoModel.from_pretrained(pretrained_model_name, device_map="auto")

# import torch
# # 加载模型配置与权重
# from dinov3.models.vision_transformer import DinoVisionTransformer
# model = DinoVisionTransformer(
# img_size=512, # 输入尺寸必须为16的倍数（如224、384、512）
# patch_size=16,
# embed_dim=1024,
# depth=24,
# num_heads=16,
# num_classes=0 # 预训练模型无需分类头
# )

# # 加载权重（关键：设置strict=False兼容不同训练阶段的权重）

# state_dict = torch.load("/mnt/PublicStoreA/liuhongji/floor-plan-object-detection-main/dinov3-main/dinov3_weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth", map_location="cuda" if torch.cuda.is_available() else "cpu")

# model.load_state_dict(state_dict, strict=False)