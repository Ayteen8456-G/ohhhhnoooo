from PIL import Image
import numpy as np
import os

mask_dir = r'D:\fufashujuji\VOCdevkit\VOC2007\data\train\labels'   # 改成你自己的标签文件夹

for name in os.listdir(mask_dir)[:5]:
    path = os.path.join(mask_dir, name)
    mask = np.array(Image.open(path))
    print(f"{name}: 形状 {mask.shape}, 最大值 {mask.max()}, 唯一值 {np.unique(mask)[:10]}")