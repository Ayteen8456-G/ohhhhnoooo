import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import torchvision.transforms.functional as TF
from dataset import RaftDataset
from modeling import DINOv3ForSegmentation, PhysicsLoss
import torch.nn.functional as F

# ========== 配置 ==========
DATA_ROOT = r'D:\fufashujuji\VOCdevkit\VOC2007\data'
BATCH_SIZE = 2
EPOCHS = 10                              # 终极微调，10轮足够
LR = 1e-6                                # 极低学习率
SHAPE_WEIGHT = 0.1
TV_WEIGHT = 0.05
# ==========================

def compute_metrics(pred, target):
    pred = F.interpolate(pred, size=target.shape[-2:], mode='bilinear', align_corners=False)
    pred = torch.softmax(pred, dim=1)
    pred_label = pred.argmax(dim=1)
    acc = (pred_label == target).float().mean().item()
    tp = ((pred_label == 1) & (target == 1)).float().sum()
    fp = ((pred_label == 1) & (target == 0)).float().sum()
    fn = ((pred_label == 0) & (target == 1)).float().sum()
    iou = (tp + 1e-8) / (tp + fp + fn + 1e-8)
    prec = (tp + 1e-8) / (tp + fp + 1e-8)
    rec = (tp + 1e-8) / (tp + fn + 1e-8)
    return acc, iou.item(), prec.item(), rec.item()

def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss, total_acc, total_iou, total_prec, total_recall = 0.0, 0.0, 0.0, 0.0, 0.0
    num_batches = 0
    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 3:
                imgs, masks, tex_weights = batch
                tex_weights = tex_weights.to(device)
            else:
                imgs, masks = batch
                tex_weights = None
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model(imgs)
            loss = criterion(preds, imgs, masks, texture_weight=tex_weights)
            total_loss += loss.item()
            acc, iou, prec, rec = compute_metrics(preds, masks)
            total_acc += acc
            total_iou += iou
            total_prec += prec
            total_recall += rec
            num_batches += 1
    return (total_loss / num_batches, total_acc / num_batches,
            total_iou / num_batches, total_prec / num_batches, total_recall / num_batches)

# ---------- 数据集 ----------
class AugmentedRaftDataset(RaftDataset):
    def __getitem__(self, idx):
        if self.use_texture:
            img, mask, tex = super().__getitem__(idx)
            if torch.rand(1) > 0.5:
                img = TF.hflip(img)
                mask = TF.hflip(mask)
                tex = TF.hflip(tex.unsqueeze(0)).squeeze(0)
            return img, mask, tex
        else:
            img, mask = super().__getitem__(idx)
            if torch.rand(1) > 0.5:
                img = TF.hflip(img)
                mask = TF.hflip(mask)
            return img, mask

train_dataset = AugmentedRaftDataset(
    img_dir=f'{DATA_ROOT}/train/images',
    mask_dir=f'{DATA_ROOT}/train/labels',
    size=512,
    use_texture=True
)
val_dataset = RaftDataset(
    img_dir=f'{DATA_ROOT}/val/images',
    mask_dir=f'{DATA_ROOT}/val/labels',
    size=512,
    use_texture=True
)
test_dataset = RaftDataset(
    img_dir=f'{DATA_ROOT}/test/images',
    mask_dir=f'{DATA_ROOT}/test/labels',
    size=512,
    use_texture=True
)

print(f"训练集: {len(train_dataset)} 张, 验证集: {len(val_dataset)} 张, 测试集: {len(test_dataset)} 张")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ---------- 加载当前最佳物理模型 ----------
model = DINOv3ForSegmentation(num_classes=2, repo_dir='./dinov3')
model.load_state_dict(torch.load('best_physics.pth', map_location='cpu'))
print("已加载 best_physics.pth")

criterion = PhysicsLoss(shape_weight=SHAPE_WEIGHT, tv_weight=TV_WEIGHT)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)

best_iou = 0.0
for epoch in range(1, EPOCHS + 1):
    model.train()
    loop = tqdm(train_loader, desc=f'Ultimate Tune {epoch}/{EPOCHS}', unit='batch')
    for batch in loop:
        if len(batch) == 3:
            imgs, masks, tex_weights = batch
            tex_weights = tex_weights.to(device)
        else:
            imgs, masks = batch
            tex_weights = None
        imgs, masks = imgs.to(device), masks.to(device)
        preds = model(imgs)
        loss = criterion(preds, imgs, masks, texture_weight=tex_weights)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        acc, iou, prec, rec = compute_metrics(preds, masks)
        loop.set_postfix(loss=loss.item(), acc=f"{acc:.3f}", iou=f"{iou:.3f}")

    val_loss, val_acc, val_iou, val_prec, val_rec = validate(model, val_loader, criterion, device)
    print(f"✅ Ultimate Epoch {epoch} 验证 | Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | IoU: {val_iou:.4f} | Prec: {val_prec:.4f} | Rec: {val_rec:.4f}")

    if val_iou > best_iou:
        best_iou = val_iou
        torch.save(model.state_dict(), 'best_ultimate.pth')
        print(f"   >> 已保存终极微调最佳模型 (IoU={best_iou:.4f})")

# ---------- 最终标准测试 ----------
print("\n========== 标准测试集评估 ==========")
model.load_state_dict(torch.load('best_ultimate.pth'))
test_loss, test_acc, test_iou, test_prec, test_rec = validate(model, test_loader, criterion, device)
print(f"Test Loss: {test_loss:.4f} | Acc: {test_acc:.4f} | IoU: {test_iou:.4f} | Prec: {test_prec:.4f} | Rec: {test_rec:.4f}")

# ---------- TTA 评估 ----------
print("\n========== TTA 测试集评估 ==========")
model.eval()
tta_iou_total = 0.0
tta_count = 0
with torch.no_grad():
    for batch in test_loader:
        # 处理纹理权重等附加输出
        if len(batch) == 3:
            imgs, masks, _ = batch
        else:
            imgs, masks = batch
        imgs, masks = imgs.to(device), masks.to(device)

        # 原图预测
        preds = model(imgs)
        # 水平翻转预测
        imgs_flip = TF.hflip(imgs)
        preds_flip = model(imgs_flip)
        preds_flip = TF.hflip(preds_flip)  # 翻转回来

        # 平均概率
        preds_avg = (torch.softmax(preds, dim=1) + torch.softmax(preds_flip, dim=1)) / 2.0
        # 转为logits用于metric计算（取argmax即可，不需要logits）
        # compute_metrics 需要 logits，这里传回未 softmax 前的 logits，但平均值是概率，我们用概率的 log 近似
        # 简便做法：直接使用平均概率的 argmax 计算指标，不经过 loss
        preds_avg_up = F.interpolate(preds_avg, size=masks.shape[-2:], mode='bilinear', align_corners=False)
        pred_label = preds_avg_up.argmax(dim=1)
        target = masks
        tp = ((pred_label == 1) & (target == 1)).float().sum()
        fp = ((pred_label == 1) & (target == 0)).float().sum()
        fn = ((pred_label == 0) & (target == 1)).float().sum()
        iou = (tp + 1e-8) / (tp + fp + fn + 1e-8)
        tta_iou_total += iou.item()
        tta_count += 1

print(f"TTA Test IoU: {tta_iou_total / tta_count:.4f}")