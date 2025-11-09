#!/usr/bin/env python
import argparse
import csv
from pathlib import Path
import cv2
from PIL import Image
from ultralytics import YOLO

ALL_LABELS = ['Column', 'Curtain Wall', 'Dimension', 'Door', 'Railing',
              'Sliding Door', 'Stair Case', 'Wall', 'Window']
def parse_opt():
    parser = argparse.ArgumentParser(description='YOLOv8 floor-plan object detection')
    parser.add_argument('-i', '--image', required=True, default='1.jpg', help='path to input image')
    parser.add_argument('-w', '--weights', default='best.pt', help='model weights')
    parser.add_argument('-c', '--conf', type=float, default=0.25, help='confidence threshold')
    parser.add_argument('-f', '--filter', nargs='+', choices=ALL_LABELS,
                        default=ALL_LABELS, help='categories to keep (default: all)')
    parser.add_argument('-o', '--output', default='result.jpg', help='output image name')
    return parser.parse_args()

def main(opt):
    if not Path(opt.image).exists():
        raise FileNotFoundError(opt.image)

    model = YOLO(opt.weights)
    image = Image.open(opt.image)
    results = model.predict(image, conf=opt.conf, verbose=False)[0]

    filtered = []
    for b in results.boxes:
        #print(b)
        name = model.names[int(b.cls)]
        if name in opt.filter:
            filtered.append(b)

    # 绘制并保存
    plotted = results.plot(boxes=filtered)[:, :, ::-1]  # RGB → BGR
    cv2.imwrite(opt.output, plotted)
    print(f'[INFO] result image saved -> {opt.output}')

    # 统计数量
    counter = {}
    for b in filtered:
        name = model.names[int(b.cls)]
        counter[name] = counter.get(name, 0) + 1

    # 写 CSV
    csv_path = 'detected_objects.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Object', 'Count'])
        for k, v in counter.items():
            writer.writerow([k, v])
    print(f'[INFO] csv saved -> {csv_path}')
    print('Counts:', counter)

if __name__ == '__main__':
    args = parse_opt()
    main(args)