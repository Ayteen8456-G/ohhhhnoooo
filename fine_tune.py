import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import torchvision.transforms.functional as TF
from dataset import RaftDataset
from modeling import DINOv3ForSegmentation, PhysicsLoss
import torch.nn.functional as F

# ========== 配置 ==========
DATA_ROOT = r'D:\fufashujuji\VOCdevkit\VOC2007\data'          # 你的数据根目录
BATCH_SIZE = 2
EPOCHS = 20                           # 微调轮数
LR = 5e-6                             # 微调学习率
# ==========================

def compute_metrics(pred, target):
    # 把预测上采样到标签大小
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

# ---------- 数据集（加入简单翻转增强） ----------
class AugmentedRaftDataset(RaftDataset):
    def __getitem__(self, idx):
        img, mask = super().__getitem__(idx)
        # 随机水平翻转
        if torch.rand(1) > 0.5:
            img = TF.hflip(img)
            mask = TF.hflip(mask)
        return img, mask

train_dataset = AugmentedRaftDataset(
    img_dir=f'{DATA_ROOT}/train/images',
    mask_dir=f'{DATA_ROOT}/train/labels',
    size=512
)
val_dataset = RaftDataset(
    img_dir=f'{DATA_ROOT}/val/images',
    mask_dir=f'{DATA_ROOT}/val/labels',
    size=512
)
test_dataset = RaftDataset(
    img_dir=f'{DATA_ROOT}/test/images',
    mask_dir=f'{DATA_ROOT}/test/labels',
    size=512
)

print(f"训练集: {len(train_dataset)} 张, 验证集: {len(val_dataset)} 张, 测试集: {len(test_dataset)} 张")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ---------- 加载最佳模型 ----------
model = DINOv3ForSegmentation(num_classes=2, repo_dir='./dinov3')
model.load_state_dict(torch.load('best_finetuned.pth', map_location='cpu'))
print("已加载 best_model.pth")

# ---------- 带权重的损失函数 ----------
class WeightedPhysicsLoss(PhysicsLoss):
    def __init__(self, class_weight=[1.0, 5.0]):
        super().__init__()
        self.weight = torch.tensor(class_weight)

    def forward(self, predictions, inputs, targets):
        predictions = torch.nn.functional.interpolate(predictions, size=targets.shape[-2:],
                                                      mode='bilinear', align_corners=False)
        self.weight = self.weight.to(targets.device)
        ce_loss = torch.nn.functional.cross_entropy(predictions, targets, weight=self.weight)

        raft_prob = torch.softmax(predictions, dim=1)[:, 1, :, :]
        tv_loss = (torch.abs(raft_prob[:, 1:, :] - raft_prob[:, :-1, :])).mean() + \
                  (torch.abs(raft_prob[:, :, 1:] - raft_prob[:, :, :-1])).mean()
        return ce_loss + 0.05 * tv_loss

criterion = WeightedPhysicsLoss(class_weight=[1.0, 3.0]) # 从5.0降到3.0
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# ---------- 微调训练 ----------
best_iou = 0.0
for epoch in range(1, EPOCHS + 1):
    model.train()
    loop = tqdm(train_loader, desc=f'Fine-tune Epoch {epoch}/{EPOCHS}', unit='batch')
    for imgs, masks in loop:
        imgs, masks = imgs.to(device), masks.to(device)
        preds = model(imgs)
        loss = criterion(preds, imgs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        acc, iou, prec, rec = compute_metrics(preds, masks)
        loop.set_postfix(loss=loss.item(), acc=f"{acc:.3f}", iou=f"{iou:.3f}")

    val_loss, val_acc, val_iou, val_prec, val_rec = validate(model, val_loader, criterion, device)
    print(f"✅ Fine-tune Epoch {epoch} 验证 | Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | IoU: {val_iou:.4f} | Prec: {val_prec:.4f} | Rec: {val_rec:.4f}")

    if val_iou > best_iou:
        best_iou = val_iou
        torch.save(model.state_dict(), 'best_finetuned.pth')
        print(f"   >> 已保存微调最佳模型 (IoU={best_iou:.4f})")

# ---------- 测试集评估 ----------
print("\n========== 测试集评估 (微调后最佳) ==========")
model.load_state_dict(torch.load('best_finetuned.pth'))
test_loss, test_acc, test_iou, test_prec, test_rec = validate(model, test_loader, criterion, device)
print(f"Test Loss: {test_loss:.4f} | Acc: {test_acc:.4f} | IoU: {test_iou:.4f} | Prec: {test_prec:.4f} | Rec: {test_rec:.4f}")