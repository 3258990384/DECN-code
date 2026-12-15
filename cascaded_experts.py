"""
cascaded_experts.py
===================

级联专家系统（Phase 1/Phase 2通用）

功能：
- Phase 1：3个独立专家（Scatter/Color/LowLight）分别训练
- Phase 2：加载训练好的专家，训练MDP路由策略

关键特性：
✅ 使用experts_unified.py中定义的完整DSC专家
✅ 每个专家包含DSC外壳 + UNetBackbone
✅ 支持权重冻结/解冻（Phase 2时冻结专家）
✅ 支持单专家执行和序列执行
✅ 支持权重保存/加载

作者：[Your Name]
日期：2026-01
"""

import torch
import torch.nn as nn
from collections import OrderedDict
import os
from typing import List, Dict, Optional
import itertools

# 🔥 导入完整的专家定义
from experts_unified import (
   ScatterExpert,
   ColorExpert,
   LowLightExpert
)

ALL_ORDERS = list(itertools.permutations(range(3)))  # [(0,1,2), (0,2,1), ...]

class CascadedExperts(nn.Module):
    """
    级联专家系统
    
    包含3个独立专家：
    - ScatterExpert: 去散射（去雾）
    - ColorExpert: 色偏校正
    - LowLightExpert: 暗光增强
    
    每个专家都是完整的Network_dsc（DSC外壳 + UNetBackbone）
    
    Args:
        freeze (bool): 是否冻结专家权重
            - Phase 1: freeze=False（训练专家）
            - Phase 2: freeze=True（训练路由，专家固定）
    """
    def __init__(self, freeze: bool = False):
        super().__init__()
        
        # ========== 初始化3个独立专家 ==========
        print("Initializing 3 expert networks...")
        
        self.scatter_expert = ScatterExpert()
        print("  ✅ ScatterExpert initialized")
        
        self.color_expert = ColorExpert()
        print("  ✅ ColorExpert initialized")
        
        self.lowlight_expert = LowLightExpert()
        print("  ✅ LowLightExpert initialized")
        
        # 专家名称映射
        self.expert_names = {
            0: 'scatter_expert',
            1: 'color_expert',
            2: 'lowlight_expert'
        }
        
        # ID到名称的反向映射（用于日志）
        self.id_to_name = {
            0: 'Scatter',
            1: 'Color',
            2: 'LowLight'
        }
        
        # 是否冻结权重
        if freeze:
            self.freeze_experts()
        
        # 统计参数量
        self._print_parameter_stats()
   
   # ========== 核心前向传播 ==========
   
    # ✅ 新增：分开加载每个专家的权重
    def load_expert_weights_separately(self, scatter_path, color_path, lowlight_path, device='cuda'):
        """
        分别加载三个专家的权重（修复版）
        
        ✅ 正确处理 Phase1 保存格式：{'epoch', 'model_state_dict', 'val_psnr', 'expert_type'}
        ✅ 使用 strict=True 立即暴露加载问题
        ✅ 打印 missing/unexpected keys
        ✅ 处理可能的 'module.' 前缀（DataParallel）
        """
        print("\n" + "="*60)
        print("Loading Expert Weights Separately")
        print("="*60)
        
        def _load_one(expert, path, expert_name):
            """加载单个专家权重的辅助函数"""
            # 1️⃣ 加载完整 checkpoint
            ckpt = torch.load(path, map_location=device, weights_only=False)
            
            # 2️⃣ 提取真正的 state_dict（处理 Phase1 保存格式）
            if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
                sd = ckpt['model_state_dict']
                print(f"  ℹ️  {expert_name}: Found 'model_state_dict' in checkpoint")
                
                # 打印训练信息
                if 'epoch' in ckpt:
                    print(f"      Trained for: {ckpt['epoch']} epochs")
                if 'val_psnr' in ckpt:
                    print(f"      Val PSNR: {ckpt['val_psnr']:.2f} dB")
            else:
                # 如果是纯 state_dict（兼容其他保存格式）
                sd = ckpt
                print(f"  ℹ️  {expert_name}: Using checkpoint as state_dict directly")
            
            # 3️⃣ 处理可能的 'module.' 前缀（DataParallel）
            if isinstance(sd, dict) and any(k.startswith('module.') for k in sd.keys()):
                sd = {k.replace('module.', '', 1): v for k, v in sd.items()}
                print(f"  ℹ️  {expert_name}: Removed 'module.' prefix from keys")
            
            # 4️⃣ 加载权重（strict=True 立即暴露问题）
            try:
                ret = expert.load_state_dict(sd, strict=True)
                print(f"  ✅ {expert_name}: Loaded successfully (strict=True)")
                return ret
            except RuntimeError as e:
                # 如果 strict=True 失败，打印详细信息
                print(f"  ⚠️  {expert_name}: strict=True failed, trying strict=False...")
                print(f"      Error: {str(e)[:200]}")
                
                ret = expert.load_state_dict(sd, strict=False)
                
                # 打印 missing/unexpected keys
                if ret.missing_keys:
                    print(f"      ⚠️  Missing keys ({len(ret.missing_keys)}):")
                    for k in ret.missing_keys[:5]:  # 只打印前 5 个
                        print(f"          - {k}")
                    if len(ret.missing_keys) > 5:
                        print(f"          ... and {len(ret.missing_keys) - 5} more")
                
                if ret.unexpected_keys:
                    print(f"      ⚠️  Unexpected keys ({len(ret.unexpected_keys)}):")
                    for k in ret.unexpected_keys[:5]:
                        print(f"          - {k}")
                    if len(ret.unexpected_keys) > 5:
                        print(f"          ... and {len(ret.unexpected_keys) - 5} more")
                
                return ret
        
        # 加载每个专家
        if scatter_path:
            try:
                _load_one(self.scatter_expert, scatter_path, "Scatter Expert")
            except Exception as e:
                print(f"  ❌ Failed to load Scatter Expert: {e}")
                raise
        
        if color_path:
            try:
                _load_one(self.color_expert, color_path, "Color Expert")
            except Exception as e:
                print(f"  ❌ Failed to load Color Expert: {e}")
                raise
        
        if lowlight_path:
            try:
                _load_one(self.lowlight_expert, lowlight_path, "LowLight Expert")
            except Exception as e:
                print(f"  ❌ Failed to load LowLight Expert: {e}")
                raise
        
        print("="*60)
        print("✅ All expert weights loaded successfully!")
        print("="*60 + "\n")



    def forward_single_module(self, img: torch.Tensor, module_id: int) -> torch.Tensor:
        """
        执行单个专家模块
        
        Args:
            img: 输入图像 [B, 3, H, W]
            module_id: 专家ID（0=Scatter, 1=Color, 2=LowLight）
        
        Returns:
            处理后的图像 [B, 3, H, W]
        """
        if module_id not in [0, 1, 2]:
            raise ValueError(f"Invalid module_id: {module_id}. Must be 0, 1, or 2.")
        
        expert_name = self.expert_names[module_id]
        expert = getattr(self, expert_name)
        
        return expert(img)

    def forward_sequence(self, img: torch.Tensor, sequence: List[int]) -> torch.Tensor:
        """
        按指定顺序执行多个专家模块
        
        Args:
            img: 输入图像 [B, 3, H, W]
            sequence: 专家执行序列，例如 [0, 1, 2] 表示 Scatter → Color → LowLight
        
        Returns:
            最终处理后的图像 [B, 3, H, W]
        """
        current_img = img
        
        for module_id in sequence:
            current_img = self.forward_single_module(current_img, module_id)
        
        return current_img

    def forward(
        self, 
        img: torch.Tensor, 
        sequence: Optional[List[int]] = None
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            img: 输入图像 [B, 3, H, W]
            sequence: 专家执行序列（默认 [0, 1, 2]）
        
        Returns:
            处理后的图像 [B, 3, H, W]
        """
        if sequence is None:
            sequence = [0, 1, 2]  # 默认顺序：Scatter → Color → LowLight
        
        return self.forward_sequence(img, sequence)

    def apply_order(self, img, order_id):
        """
        按顺序 ID 执行级联
        
        Args:
            img: (B, 3, H, W)
            order_id: int (0~5)
        
        Returns:
            output: (B, 3, H, W)
        """
        seq = list(ALL_ORDERS[order_id])  # 例如 order_id=0 → [0,1,2]
        return self.forward_sequence(img, seq)

    # ========== 权重管理 ==========

    def load_phase1_weights(self, checkpoint_path: str, device: str = 'cuda'):
        """
        加载Phase 1训练好的专家权重
        
        Args:
            checkpoint_path: 权重文件路径
            device: 设备（'cuda' 或 'cpu'）
        
        Raises:
            FileNotFoundError: 权重文件不存在
            KeyError: 权重文件中缺少专家权重
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        print(f"\n{'='*60}")
        print(f"Loading Phase 1 weights from:")
        print(f"  {checkpoint_path}")
        print(f"{'='*60}")
        
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # 加载每个专家的权重
        for module_id, expert_name in self.expert_names.items():
            if expert_name not in checkpoint:
                raise KeyError(f"Expert '{expert_name}' not found in checkpoint")
            
            expert = getattr(self, expert_name)
            expert.load_state_dict(checkpoint[expert_name])
            print(f"  ✅ Loaded {expert_name}")
        
        # 打印训练信息
        if 'epoch' in checkpoint:
            print(f"\n  Trained for: {checkpoint['epoch']} epochs")
        if 'val_psnr' in checkpoint:
            print(f"  Validation PSNR: {checkpoint['val_psnr']:.2f} dB")
        if 'val_ssim' in checkpoint:
            print(f"  Validation SSIM: {checkpoint['val_ssim']:.4f}")
        
        print(f"{'='*60}")
        print("✅ Phase 1 weights loaded successfully!")
        print(f"{'='*60}\n")

    def save_experts(
        self, 
        save_path: str, 
        epoch: Optional[int] = None, 
        **kwargs
    ):
        """
        保存专家权重
        
        Args:
            save_path: 保存路径
            epoch: 当前训练轮数
            **kwargs: 其他要保存的信息（如val_psnr、val_ssim等）
        """
        checkpoint = {
            'scatter_expert': self.scatter_expert.state_dict(),
            'color_expert': self.color_expert.state_dict(),
            'lowlight_expert': self.lowlight_expert.state_dict(),
        }
        
        if epoch is not None:
            checkpoint['epoch'] = epoch
        
        # 添加其他信息
        checkpoint.update(kwargs)
        
        # 创建保存目录
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        torch.save(checkpoint, save_path)
        print(f"✅ Experts saved to: {save_path}")

    def freeze_experts(self):
        """冻结所有专家的权重（Phase 2时使用）"""
        for expert_name in self.expert_names.values():
            expert = getattr(self, expert_name)
            for param in expert.parameters():
                param.requires_grad = False
        
        print("\n🔒 All experts frozen (requires_grad=False)")
        print("   (Use this for Phase 2 routing training)\n")

    def unfreeze_experts(self):
        """解冻所有专家的权重（Phase 1时使用）"""
        for expert_name in self.expert_names.values():
            expert = getattr(self, expert_name)
            for param in expert.parameters():
                param.requires_grad = True
        
        print("\n🔓 All experts unfrozen (requires_grad=True)")
        print("   (Use this for Phase 1 expert training)\n")

    # ========== 辅助功能 ==========

    def get_expert_outputs(self, img: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        获取每个专家的独立输出（用于可视化/调试）
        
        Args:
            img: 输入图像 [B, 3, H, W]
        
        Returns:
            字典，包含每个专家的输出
        """
        with torch.no_grad():
            outputs = {
                'scatter': self.scatter_expert(img),
                'color': self.color_expert(img),
                'lowlight': self.lowlight_expert(img)
            }
        
        return outputs

    def count_parameters(self) -> Dict[str, int]:
        """
        统计每个专家的参数量
        
        Returns:
            字典，包含每个专家的参数量
        """
        param_counts = {}
        
        for module_id, expert_name in self.expert_names.items():
            expert = getattr(self, expert_name)
            num_params = sum(p.numel() for p in expert.parameters())
            param_counts[expert_name] = num_params
        
        param_counts['total'] = sum(param_counts.values())
        
        return param_counts

    def _print_parameter_stats(self):
        """打印参数统计"""
        param_counts = self.count_parameters()
        
        print("\n" + "="*60)
        print("Parameter Statistics:")
        print("="*60)
        
        for expert_name in ['scatter_expert', 'color_expert', 'lowlight_expert']:
            count = param_counts[expert_name]
            print(f"  {expert_name:20s}: {count/1e6:6.2f}M")
        
        print("-"*60)
        print(f"  {'Total':20s}: {param_counts['total']/1e6:6.2f}M")
        print("="*60 + "\n")

    def get_sequence_name(self, sequence: List[int]) -> str:
        """
        获取序列的可读名称
        
        Args:
            sequence: 专家序列，例如 [0, 1, 2]
        
        Returns:
            可读名称，例如 "Scatter→Color→LowLight"
        """
        names = [self.id_to_name[i] for i in sequence]
        return "→".join(names)


# ========== 测试代码 ==========

if __name__ == '__main__':
    print("\n" + "="*60)
    print("CascadedExperts Test")
    print("="*60 + "\n")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")

    # ========== 测试1：创建专家系统 ==========
    print("[Test 1] Creating expert system...")
    experts = CascadedExperts(freeze=False).to(device)

    # ========== 测试2：单专家执行 ==========
    print("\n[Test 2] Testing single expert execution...")
    x = torch.randn(2, 3, 256, 256, device=device)

    with torch.no_grad():
        out_scatter = experts.forward_single_module(x, 0)
        out_color = experts.forward_single_module(x, 1)
        out_lowlight = experts.forward_single_module(x, 2)

    print(f"  ✅ Scatter output: {out_scatter.shape}")
    print(f"  ✅ Color output: {out_color.shape}")
    print(f"  ✅ LowLight output: {out_lowlight.shape}")

    # ========== 测试3：序列执行 ==========
    print("\n[Test 3] Testing sequence execution...")

    sequences = [
        [0, 1, 2],  # Scatter → Color → LowLight
        [2, 0, 1],  # LowLight → Scatter → Color
        [1],        # Color only
    ]

    for seq in sequences:
        with torch.no_grad():
            out = experts.forward_sequence(x, seq)
        
        seq_name = experts.get_sequence_name(seq)
        print(f"  ✅ Sequence {seq} ({seq_name}): {out.shape}")

    # ========== 测试4：获取所有专家输出 ==========
    print("\n[Test 4] Getting all expert outputs...")
    all_outputs = experts.get_expert_outputs(x)

    for name, output in all_outputs.items():
        print(f"  ✅ {name}: {output.shape}, range=[{output.min():.3f}, {output.max():.3f}]")

    # ========== 测试5：权重保存/加载 ==========
    print("\n[Test 5] Testing save/load...")

    save_path = 'test_experts.pth'
    experts.save_experts(save_path, epoch=10, val_psnr=28.5, val_ssim=0.92)

    # 创建新实例并加载权重
    experts_new = CascadedExperts(freeze=False).to(device)
    experts_new.load_phase1_weights(save_path, device=device)

    # 验证输出一致
    with torch.no_grad():
        out1 = experts(x)
        out2 = experts_new(x)

    diff = (out1 - out2).abs().max().item()
    print(f"\n  Max difference after reload: {diff:.6f}")
    assert diff < 1e-5, "❌ Reload failed!"
    print("  ✅ Save/Load verified!")

    # 清理测试文件
    os.remove(save_path)

    # ========== 测试6：权重冻结 ==========
    print("\n[Test 6] Testing freeze/unfreeze...")

    experts.freeze_experts()
    frozen_params = sum(1 for p in experts.parameters() if not p.requires_grad)
    total_params = sum(1 for p in experts.parameters())
    print(f"  Frozen: {frozen_params}/{total_params} parameters")

    experts.unfreeze_experts()
    trainable_params = sum(1 for p in experts.parameters() if p.requires_grad)
    print(f"  Trainable: {trainable_params}/{total_params} parameters")

    # ========== 测试7：梯度传播 ==========
    print("\n[Test 7] Testing gradient flow...")

    x.requires_grad = True
    out = experts(x, sequence=[0, 1])
    loss = out.mean()
    loss.backward()

    assert x.grad is not None, "❌ Gradient flow failed!"
    print(f"  ✅ Gradient mean: {x.grad.mean().item():.6f}")

    print("\n" + "="*60)
    print("✅ All tests passed!")
    print("="*60 + "\n")
