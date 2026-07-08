import torch
import sys
sys.path.insert(0, '.')

# 1. 导入
try:
    from modeling import DINOv3ForSegmentation, PhysicsLoss
    print("✅ 模型文件导入成功")
except Exception as e:
    print(f"❌ 导入失败: {e}")
    sys.exit(1)

# 2. 创建模型
try:
    model = DINOv3ForSegmentation(num_classes=2, pretrained=False, repo_dir='./dinov3')
    print("✅ 模型创建成功")
except Exception as e:
    print(f"❌ 模型创建失败: {e}")
    sys.exit(1)

# 3. 前向传播（假数据）
dummy_img = torch.randn(2, 3, 224, 224)
try:
    out = model(dummy_img)
    print(f"✅ 前向传播成功，输出形状: {out.shape}")
except Exception as e:
    print(f"❌ 前向传播失败: {e}")
    sys.exit(1)

# 4. 损失计算（适配输出尺寸）
criterion = PhysicsLoss()
# out 的形状通常是 (B, 2, 14, 14) 或 (B, 2, H, W)
# 生成同尺寸的假标签
dummy_target = torch.randint(0, 2, out.shape[2:])  # (H, W)
dummy_target = dummy_target.unsqueeze(0).expand(out.shape[0], -1, -1)  # (B, H, W)
try:
    loss = criterion(out, dummy_img, dummy_target)
    print(f"✅ 损失计算成功，值: {loss.item():.4f}")
except Exception as e:
    print(f"❌ 损失计算失败: {e}")
    sys.exit(1)

# 5. 反向传播
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
try:
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print("✅ 反向传播成功")
except Exception as e:
    print(f"❌ 反向传播失败: {e}")
    sys.exit(1)

print("\n🎉 所有测试通过！")