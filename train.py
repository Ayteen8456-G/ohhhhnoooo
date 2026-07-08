import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import RaftDataset
from modeling import DINOv3ForSegmentation, PhysicsLoss

# ========== 配置（改成你真实的数据根目录）==========
DATA_ROOT = r'D:\fufashujuji\VOCdevkit\VOC2007\data'          # 包含 train / val / test 的那个文件夹
BATCH_SIZE = 2
EPOCHS = 20
LR = 1e-4
# ====================================================

import torch.nn.functional as F


def compute_metrics(pred, target):
    # 加入这一行：把预测上采样到和标签相同的大小
    pred = F.interpolate(pred, size=target.shape[-2:],
                         mode='bilinear', align_corners=False)

    pred = torch.softmax(pred, dim=1)
    pred_label = pred.argmax(dim=1)

    acc = (pred_label == target).float().mean().item()

    tp = ((pred_label == 1) & (target == 1)).float().sum()
    fp = ((pred_label == 1) & (target == 0)).float().sum()
    fn = ((pred_label == 0) & (target == 1)).float().sum()

    iou = (tp + 1e-8) / (tp + fp + fn + 1e-8)
    precision = (tp + 1e-8) / (tp + fp + 1e-8)
    recall = (tp + 1e-8) / (tp + fn + 1e-8)

    return acc, iou.item(), precision.item(), recall.item()

def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss, total_acc, total_iou, total_prec, total_recall = 0.0, 0.0, 0.0, 0.0, 0.0
    num_batches = 0
    with torch.no_grad():
        for imgs, masks in dataloader:
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model(imgs)
            loss = criterion(preds, imgs, masks)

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
train_dataset = RaftDataset(
    img_dir=r'{}\train\images'.format(DATA_ROOT),
    mask_dir=r'{}\train\labels'.format(DATA_ROOT),
    size=512
)
val_dataset = RaftDataset(
    img_dir=r'{}\val\images'.format(DATA_ROOT),
    mask_dir=r'{}\val\labels'.format(DATA_ROOT),
    size=512
)
test_dataset = RaftDataset(
    img_dir=r'{}\test\images'.format(DATA_ROOT),
    mask_dir=r'{}\test\labels'.format(DATA_ROOT),
    size=512
)

print(f"训练集: {len(train_dataset)} 张, 验证集: {len(val_dataset)} 张, 测试集: {len(test_dataset)} 张")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ---------- 模型、损失、优化器 ----------
model = DINOv3ForSegmentation(num_classes=2, repo_dir='./dinov3')
criterion = PhysicsLoss()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# ---------- 训练 + 验证 ----------
best_iou = 0.0
for epoch in range(1, EPOCHS + 1):
    # 训练
    model.train()
    loop = tqdm(train_loader, desc=f'Epoch {epoch}/{EPOCHS}', unit='batch')
    for imgs, masks in loop:
        imgs, masks = imgs.to(device), masks.to(device)
        preds = model(imgs)
        loss = criterion(preds, imgs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        acc, iou, prec, rec = compute_metrics(preds, masks)
        loop.set_postfix(loss=loss.item(), acc=f"{acc:.3f}", iou=f"{iou:.3f}")

    # 验证
    val_loss, val_acc, val_iou, val_prec, val_rec = validate(model, val_loader, criterion, device)
    print(f"✅ Epoch {epoch} 验证 | Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | IoU: {val_iou:.4f} | Prec: {val_prec:.4f} | Rec: {val_rec:.4f}")

    # 保存最佳模型
    if val_iou > best_iou:
        best_iou = val_iou
        torch.save(model.state_dict(), 'best_model.pth')
        print(f"   >> 已保存新的最佳模型 (IoU={best_iou:.4f})")

# ---------- 测试集最终评估 ----------
print("\n========== 测试集评估 ==========")
test_loss, test_acc, test_iou, test_prec, test_rec = validate(model, test_loader, criterion, device)
print(f"Test Loss: {test_loss:.4f} | Acc: {test_acc:.4f} | IoU: {test_iou:.4f} | Prec: {test_prec:.4f} | Rec: {test_rec:.4f}")

# 加载最佳模型再测一次
model.load_state_dict(torch.load('best_model.pth'))
test_loss, test_acc, test_iou, test_prec, test_rec = validate(model, test_loader, criterion, device)
print(f"Best Model Test | Loss: {test_loss:.4f} | Acc: {test_acc:.4f} | IoU: {test_iou:.4f} | Prec: {test_prec:.4f} | Rec: {test_rec:.4f}")