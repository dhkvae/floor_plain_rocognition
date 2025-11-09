# remap_inplace.py
import os, sys

old2new = {0: 0, 3: 1, 5: 2, 7: 3, 8: 4}   # 原ID→新ID
data_dir = "datasets_new"                        # 数据集根目录

def remap_file(path):
    """单文件原地重写"""
    with open(path, 'r') as f:
        lines = f.readlines()
    with open(path, 'w') as f:
        for line in lines:
            cls, *xywh = line.split()
            new_cls = old2new.get(int(cls))
            if new_cls is not None:          # 只保留要的 5 类
                f.write(f"{new_cls} {' '.join(xywh)}\n")

def walk_and_remap(split):
    label_root = os.path.join(data_dir, split, "labels")
    for f in os.listdir(label_root):
        remap_file(os.path.join(label_root, f))

for split in ["train", "val", "test"]:
    walk_and_remap(split)

print("✅ 所有 labels 已原地映射为 0-4，文件夹结构未变")