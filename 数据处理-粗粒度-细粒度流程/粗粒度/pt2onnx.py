from ultralytics import YOLO
# 加载训练好的 YOLO 模型（.pt 文件）
# model = YOLO("best.pt")
# # 导出为 ONNX 格式
# model.export(format="onnx")
import torch, yaml, textwrap

ckpt = torch.load('best.pt', weights_only=False)   # 一行搞定

print('================ 1. 训练快照 =================')
for k in ['epoch', 'date', 'git', 'hyp', 'ema', 'maps']:
    v = ckpt.get(k)
    if v is not None:
        print(f'{k}: {v}')

print('\n================ 2. 模型 yaml =================')
model = YOLO('best.pt')
args = model.model.args          #  ultralytics 内部参数 dict
nc   = model.model.nc            #  类别数
names= model.names               #  类别名

dump = {
    'nc'      : nc,
    'scales'  : args.get('scales'),
    'backbone': args.get('backbone'),
    'head'    : args.get('head')
}
print(yaml.dump(dump, default_flow_style=False))

print('\n================ 3. 逐层参数 shape & 量级 =================')
total = 0
for name, p in model.model.named_parameters():
    sh = tuple(p.shape)
    params = p.numel()
    total += params
    if params > 1e6:   # 只打印 >1M 的块
        print(f'{name:50s} {sh}  {params/1e6:.2f}M')
print('Total params:', f'{total/1e6:.2f}M')

print(YOLO('best.pt').names)

print('训练时 imgsz:', model.ckpt['train_args']['imgsz'])
print(model.model.stride)   # tensor([ 8., 16., 32.])