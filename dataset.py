import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF
import cv2

class RaftDataset(Dataset):
    """
    海上浮筏语义分割数据集加载器。
    支持：
      - 自动从文件夹读取 JPG/PNG 影像和 PNG 标签
      - 统一缩放到指定尺寸
      - 可选生成纹理权重图（用于抑制波浪误检）
    """
    def __init__(self, img_dir, mask_dir, size=512, use_texture=False):
        """
        参数：
            img_dir (str): 存放影像的文件夹路径（支持 .jpg/.jpeg/.png）
            mask_dir (str): 存放标签的文件夹路径（.png，0=背景，1或255=浮筏）
            size (int): 影像和标签统一缩放的尺寸（默认512）
            use_texture (bool): 是否生成纹理权重图用于损失加权
        """
        super().__init__()
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.size = size
        self.use_texture = use_texture

        # 收集所有影像文件（支持 jpg/jpeg/png）
        self.img_names = [
            f for f in os.listdir(img_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        """
        返回：
            如果 use_texture=True: (img_tensor, mask_tensor, texture_weight)
            否则: (img_tensor, mask_tensor)
        """
        name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, name)

        # 标签文件名：将影像后缀替换为 .png
        mask_name = os.path.splitext(name)[0] + '.png'
        mask_path = os.path.join(self.mask_dir, mask_name)

        # ---------- 1. 读取影像 ----------
        img = Image.open(img_path).convert('RGB')

        # ---------- 2. 读取标签 ----------
        mask = Image.open(mask_path).convert('L')   # 单通道灰度

        # ---------- 3. 统一尺寸 ----------
        img = TF.resize(img, [self.size, self.size])
        mask = TF.resize(mask, [self.size, self.size], interpolation=TF.InterpolationMode.NEAREST)

        # ---------- 4. 转为 Tensor ----------
        img_tensor = TF.to_tensor(img)               # (3, H, W) 自动归一化到 [0,1]
        mask_np = np.array(mask, dtype=np.int64)
        mask_tensor = torch.from_numpy(mask_np).long()
        # 标签二值化：值>0的像素视为浮筏(1)，其余为背景(0)
        mask_tensor = (mask_tensor > 0).long()

        # ---------- 5. 可选：生成纹理权重图 ----------
        if self.use_texture:
            texture_weight = self.compute_texture_weight(img_tensor)  # (H, W)
            return img_tensor, mask_tensor, texture_weight
        else:
            return img_tensor, mask_tensor

    def compute_texture_weight(self, img_tensor):
        """
        使用 Gabor 滤波器计算纹理强度，并转换为损失权重。
        高纹理区域（如波浪） → 低权重，让模型减少对这些区域的关注。
        返回：
            texture_weight (Tensor): shape (H, W)，值在 [0.16, 1.0] 之间
        """
        # 将 Tensor 转为 numpy 灰度图 (0-255)
        img_np = (img_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

        # Gabor 滤波器参数
        ksize = 15          # 核大小
        sigma = 4.0         # 高斯标准差
        theta_list = [0, np.pi/4, np.pi/2, 3*np.pi/4]  # 方向
        lambd = 10.0        # 波长
        gamma = 0.5         # 椭圆率

        texture = np.zeros_like(gray, dtype=np.float32)
        for theta in theta_list:
            kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, 0, ktype=cv2.CV_32F)
            filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
            texture += np.abs(filtered)

        # 归一化到 [0, 1]
        texture = (texture - texture.min()) / (texture.max() - texture.min() + 1e-8)

        # 转换为权重：波浪处（纹理强）权重低，抑制其在损失中的贡献
        weight = 1.0 / (1.0 + texture * 5.0)   # 波浪处 weight≈0.16，平静处≈1.0
        return torch.from_numpy(weight).float()