import os
import random
import shutil

# 设置随机种子以确保可重复性
random.seed(42)

# 数据集路径
dataset_paths = {
    'dx9': 'pic_annotions/dx9',
    'dx10': 'pic_annotions/dx10',
    'dx18': 'pic_annotions/dx18'
}

# 输出路径
output_path = 'pic_annotions/dataset'
os.makedirs(output_path, exist_ok=True)

# 创建训练集、验证集和测试集的目录
splits = ['train', 'val', 'test']
for split in splits:
    os.makedirs(os.path.join(output_path, split, 'images'), exist_ok=True)
    os.makedirs(os.path.join(output_path, split, 'labels'), exist_ok=True)

# 遍历每个数据集
for dataset_name, dataset_path in dataset_paths.items():
    # 获取所有图像文件
    image_files = [f for f in os.listdir(dataset_path) if f.endswith('.png')]
    random.shuffle(image_files)  # 随机打乱文件顺序

    # 按比例分配到训练集、验证集和测试集
    train_split = int(len(image_files) * 0.7)
    val_split = int(len(image_files) * 0.85)

    train_images = image_files[:train_split]
    val_images = image_files[train_split:val_split]
    test_images = image_files[val_split:]

    # 复制文件到对应的目录
    for split, images in zip(splits, [train_images, val_images, test_images]):
            for image_file in images:
                # 检查是否有对应的标注文件
                label_file = os.path.splitext(image_file)[0] + '.txt'
                if not os.path.exists(os.path.join(dataset_path, label_file)):
                    continue  # 跳过没有标注文件的图像

                image_path = os.path.join(dataset_path, image_file)
                label_path = os.path.join(dataset_path, label_file)

                output_image_path = os.path.join(output_path, split, 'images', image_file)
                output_label_path = os.path.join(output_path, split, 'labels', label_file)

                shutil.copy(image_path, output_image_path)
                shutil.copy(label_path, output_label_path)

# 生成 data.yaml 文件
data_yaml_path = os.path.join(output_path, 'data.yaml')
with open(data_yaml_path, 'w') as f:
    f.write(f"train: {os.path.join(output_path, 'train', 'images')}\n")
    f.write(f"val: {os.path.join(output_path, 'val', 'images')}\n")
    f.write(f"test: {os.path.join(output_path, 'test', 'images')}\n\n")
    f.write("nc: 4\n")
    f.write("names: ['column', 'wall', 'door', 'window']\n")

print("数据集构建完成，data.yaml 文件已生成。")