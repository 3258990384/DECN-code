"""
experts_unified.py
==================

Phase 1的3个独立DSC-UNet专家

每个专家：
- 完整的DSC_Net（DSC外壳）
- 内部包含OptimalUNet（来自Unet5_IJCAI.py）
- 输入：退化RGB图像 [B, 3, H, W]
- 输出：增强RGB图像 [B, 3, H, W]

专家配置：
- ScatterExpert（去散射）
- ColorExpert（色偏校正）
- LowLightExpert（暗光增强）

作者：[Your Name]
日期：2026-01
"""

import torch
import torch.nn as nn

# 🔥 导入清理后的DSC
from DSC_ICME_NAS import DSC_Net


class ScatterExpert(nn.Module):
    """
    散射校正专家
    
    功能：去除水下散射效应（雾化）
    训练数据：散射合成对 (degraded, clean)
    """
    def __init__(self):
        super().__init__()
        # 🔥 完整的DSC网络（包含OptimalUNet）
        self.net = DSC_Net()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 退化图像 [B, 3, H, W]
        
        Returns:
            增强图像 [B, 3, H, W]
        """
        return self.net(x)
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ColorExpert(nn.Module):
    """
    色偏校正专家
    
    功能：修正蓝绿色偏
    训练数据：色偏合成对 (degraded, clean)
    """
    def __init__(self):
        super().__init__()
        self.net = DSC_Net()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LowLightExpert(nn.Module):
    """
    暗光增强专家
    
    功能：提升亮度 + 对比度
    训练数据：暗光合成对 (degraded, clean)
    """
    def __init__(self):
        super().__init__()
        self.net = DSC_Net()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ========== 工厂函数 ==========

def create_scatter_expert(**kwargs):
    """创建Scatter专家"""
    return ScatterExpert()

def create_color_expert(**kwargs):
    """创建Color专家"""
    return ColorExpert()

def create_lowlight_expert(**kwargs):
    """创建LowLight专家"""
    return LowLightExpert()


# ========== 测试代码 ==========

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}\n")
    
    print("="*60)
    print("3个DSC专家网络测试")
    print("="*60)
    
    # 创建3个专家
    scatter = create_scatter_expert().to(device)
    color = create_color_expert().to(device)
    lowlight = create_lowlight_expert().to(device)
    
    # 参数量
    print(f"\n[参数量统计]")
    print(f"  Scatter:  {scatter.count_parameters()/1e6:.2f}M")
    print(f"  Color:    {color.count_parameters()/1e6:.2f}M")
    print(f"  LowLight: {lowlight.count_parameters()/1e6:.2f}M")
    
    # 前向传播
    print(f"\n[前向传播测试]")
    x = torch.randn(2, 3, 256, 256, device=device)
    
    with torch.no_grad():
        out_s = scatter(x)
        out_c = color(x)
        out_l = lowlight(x)
    
    print(f"  ✓ Scatter: {out_s.shape}, range=[{out_s.min():.3f}, {out_s.max():.3f}]")
    print(f"  ✓ Color:   {out_c.shape}, range=[{out_c.min():.3f}, {out_c.max():.3f}]")
    print(f"  ✓ LowLight: {out_l.shape}, range=[{out_l.min():.3f}, {out_l.max():.3f}]")
    
    # 梯度测试
    print(f"\n[梯度测试]")
    x.requires_grad = True
    out = scatter(x)
    loss = out.mean()
    loss.backward()
    
    assert x.grad is not None, "梯度传播失败"
    print(f"  ✓ 梯度传播正常, grad_mean={x.grad.mean().item():.6f}")
    
    # 速度测试
    print(f"\n[速度测试]")
    import time
    
    scatter.eval()
    x_speed = torch.randn(1, 3, 256, 256, device=device)
    
    with torch.no_grad():
        # 预热
        for _ in range(10):
            _ = scatter(x_speed)
        
        # 测速
        if device == 'cuda':
            torch.cuda.synchronize()
        
        t0 = time.time()
        num_runs = 50
        for _ in range(num_runs):
            _ = scatter(x_speed)
        
        if device == 'cuda':
            torch.cuda.synchronize()
        
        elapsed = time.time() - t0
    
    avg_time = (elapsed / num_runs) * 1000
    print(f"  单张256×256图像: {avg_time:.2f}ms")
    print(f"  吞吐量: {num_runs/elapsed:.2f} images/sec")
    
    print("\n" + "="*60)
    print("✅ 所有测试通过！")
    print("="*60)
    
    # 保存示例
    print("\n[保存检查点示例]")
    print("  torch.save(scatter.state_dict(), 'scatter_best.pth')")
    print("  torch.save(color.state_dict(), 'color_best.pth')")
    print("  torch.save(lowlight.state_dict(), 'lowlight_best.pth')")
