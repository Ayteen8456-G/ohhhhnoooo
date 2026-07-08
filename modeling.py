import torch
import torch.nn as nn
import torch.nn.functional as F

class DINOv3ForSegmentation(nn.Module):
    def __init__(self, num_classes=2, pretrained=False, repo_dir='./dinov3'):
        super().__init__()
        # 创建模型结构（随机初始化）
        self.backbone = torch.hub.load(
            repo_dir,
            'dinov3_vitb16',
            source='local',
            pretrained=False
        )

        # 手动加载下载好的权重
        checkpoint = torch.load('./dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth', map_location='cpu', weights_only=True)

        # 有些权重文件直接就是 state_dict，有些会包一层 'model' 键
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint

        # 加载到模型中
        self.backbone.load_state_dict(state_dict, strict=True)
        self.seg_head = nn.Sequential(
            nn.Conv2d(768, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, num_classes, kernel_size=1)
        )

    def forward(self, x):
        out = self.backbone.forward_features(x)

        # 处理字典输出
        if isinstance(out, dict):
            if 'x_norm_patchtokens' in out:
                features = out['x_norm_patchtokens']
            elif 'x_prenorm' in out:
                features = out['x_prenorm']
            else:
                # 打印可用键，方便调试
                print("可用的输出键:", out.keys())
                raise KeyError("无法找到 patch 特征")
        elif isinstance(out, (list, tuple)):
            features = out[-1]
        else:
            features = out

        # 调整形状
        if features.dim() == 3:
            B, N, C = features.shape
            H = W = int(N ** 0.5)
            features = features.transpose(1, 2).view(B, C, H, W)
        elif features.dim() != 4:
            raise RuntimeError(f"意外特征形状: {features.shape}")

        return self.seg_head(features)


class PhysicsLoss(nn.Module):
    def __init__(self, shape_weight=0.1, tv_weight=0.05):
        super().__init__()
        self.shape_weight = shape_weight
        self.tv_weight = tv_weight

    def forward(self, predictions, inputs, targets, texture_weight=None):
        """
        predictions: (B, C, H, W)  logits
        inputs: (B, 3, H, W)  原始RGB图像（暂时未用，可留待扩展）
        targets: (B, H, W)  真实标签
        texture_weight: (B, H, W) 纹理权重图（高纹理处权重低），用于抑制波浪
        """
        # 上采样到标签大小
        predictions = F.interpolate(predictions, size=targets.shape[-2:],
                                    mode='bilinear', align_corners=False)

        # ---------- 基础交叉熵（支持纹理加权）----------
        if texture_weight is not None:
            # 使用 reduction='none' 然后加权平均
            ce_loss = F.cross_entropy(predictions, targets, reduction='none')
            ce_loss = (ce_loss * texture_weight).mean()
        else:
            ce_loss = F.cross_entropy(predictions, targets)

        raft_prob = torch.softmax(predictions, dim=1)[:, 1, :, :]  # (B, H, W)

        # ---------- 平滑损失 ----------
        tv_loss = (torch.abs(raft_prob[:, 1:, :] - raft_prob[:, :-1, :])).mean() + \
                  (torch.abs(raft_prob[:, :, 1:] - raft_prob[:, :, :-1])).mean()

        # ---------- 形状紧凑性损失 ----------
        shape_loss = self.compute_compactness_loss(raft_prob)

        return ce_loss + self.tv_weight * tv_loss + self.shape_weight * shape_loss

    def compute_compactness_loss(self, prob_map):
        """概率图的可微形状紧凑性惩罚（基于面积与周长的比值）"""
        B = prob_map.shape[0]
        loss = 0.0
        for b in range(B):
            p = prob_map[b]  # (H, W)
            area = p.sum()
            if area < 10:    # 忽略极小区域
                continue
            # 近似周长：概率图的梯度幅值之和
            dy = torch.abs(p[1:, :] - p[:-1, :])
            dx = torch.abs(p[:, 1:] - p[:, :-1])
            perimeter = dy.sum() + dx.sum() + 1e-6
            compactness = area / (perimeter ** 2 + 1e-6)
            # 期望紧凑度参考：正方形 ≈ 1/(4^2)=0.0625，圆形 ≈ 1/(2π)²≈0.025
            # 设定下限 0.03，低于此值说明形状太细长
            loss += torch.clamp(0.03 - compactness, min=0).mean()
        return loss / B
