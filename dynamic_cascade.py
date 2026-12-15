"""
dynamic_cascade.py
==================
动态级联执行器 - Phase 2 核心模块

功能:
1. 多步路由决策(前2步控制器选择,第3步自动)
2. 向量化专家执行
3. 轨迹记录(状态、动作、log_prob、熵、masks)
4. 顺序统计与可视化

P0/P1/P2 修复:
✅ 最后一步的 mask 检查与修复逻辑
✅ GPU 同步优化(encode_order)
✅ loss_fn 返回值兼容性
✅ 空 mask 保护
✅ P2 修复: 添加 masks 到 trajectory 返回值
"""

import torch
import itertools
import numpy as np

# ========== 1. 全局排列映射 ==========
ALL_ORDERS = list(itertools.permutations(range(3)))  # [(0,1,2), (0,2,1), ...]
ORDER_TO_ID = {order: idx for idx, order in enumerate(ALL_ORDERS)}
ID_TO_ORDER = ALL_ORDERS


def encode_order(order_tensor):
    """
    将排列张量转换为 ID
    
    ✅ P1 修复:减少 GPU 同步,先整体 detach().cpu()
    
    Args:
        order_tensor: (B, 3) LongTensor,如 [[0,1,2], [2,0,1]]
    
    Returns:
        order_ids: (B,) LongTensor,如 [0, 4]
    """
    B = order_tensor.size(0)
    device = order_tensor.device
    
    # ✅ 先整体转到 CPU,避免逐样本同步
    order_cpu = order_tensor.detach().cpu()
    
    order_ids = torch.zeros(B, dtype=torch.long)
    
    for b in range(B):
        # ✅ 用 tolist() 代替 numpy(减少一次转换)
        order_tuple = tuple(order_cpu[b].tolist())
        order_ids[b] = ORDER_TO_ID[order_tuple]
    
    return order_ids.to(device)


def decode_order(order_id):
    """
    将 ID 转换为排列
    
    Args:
        order_id: int (0~5) 或 LongTensor (B,)
    
    Returns:
        order: list 或 Tensor (B, 3)
    """
    if isinstance(order_id, int):
        return list(ID_TO_ORDER[order_id])
    else:
        B = order_id.size(0)
        device = order_id.device
        orders = torch.zeros(B, 3, dtype=torch.long, device=device)
        for b in range(B):
            orders[b] = torch.LongTensor(ID_TO_ORDER[order_id[b].item()])
        return orders


# ========== 2. 动态级联执行器(修复版) ==========
class DynamicCascadeExecutor:
    """
    多步级联执行器(P0/P1/P2 修复版)
    
    核心功能:
    1. 动态路由决策(前2步控制器,第3步自动)
    2. 向量化专家执行
    3. 轨迹记录与统计
    
    Args:
        experts: CascadedExperts 对象
        state_encoder: StateEncoder 对象
        controller: MultiStepController 对象
        num_experts: 专家数量(默认 3)
    """
    def __init__(self, experts, state_encoder, controller, num_experts=3):
        self.experts = experts
        self.state_encoder = state_encoder
        self.controller = controller
        self.num_experts = num_experts
        
    def forward_dynamic(self, x, temperature=1.0, training=True, 
                       return_trajectory=False, epsilon=0.0):
        """
        动态顺序执行(控制器决策)
        
        ✅ P0 修复:
        1. 每步决策前检查 mask 是否有空行
        2. 最后一步修复 remain != 1 的情况
        3. 每步输出 clamp 到 [0,1]
        
        ✅ P2 修复:
        1. 添加 masks_history 记录每步的 mask 状态
        2. trajectory 返回值中包含 'masks' 键
        
        Args:
            x: (B, 3, H, W) 输入图像,范围 [0,1]
            temperature: 温度系数(>1 更探索,<1 更确定)
            training: 是否训练模式(采样 vs argmax)
            return_trajectory: 是否返回完整轨迹
        
        Returns:
            如果 return_trajectory=False:
                x_final: (B, 3, H, W) 最终输出
            如果 return_trajectory=True:
                x_final: (B, 3, H, W) 最终输出
                trajectory: dict, 包含:
                    - states: list of (B, state_dim)
                    - actions: list of (B,)
                    - log_probs: list of (B,)
                    - entropies: list of (B,)
                    - images: list of (B, 3, H, W)
                    - masks: (B, num_steps) bool tensor  ✅ 新增
                    - final_order: (B, 3) 最终顺序
        """
        B = x.size(0)
        device = x.device
        
        # 初始化 mask (True=可选, False=不可选)
        mask = torch.ones(B, self.num_experts, dtype=torch.bool, device=device)
        
        # 轨迹记录
        states = []
        actions = []
        log_probs = []
        entropies = []
        images = [x.clone()]
        masks_history = []  # ✅ P2 新增：记录每步的 mask
        
        x_t = x
        
        # ========== 执行 3 步决策 ==========
        for step in range(self.num_experts):
            # ✅ P2: 在决策前记录当前 mask 状态
            masks_history.append(mask.clone())
            
            # ✅ P0 修复:确保输入在合法范围
            x_t = x_t.clamp(0.0, 1.0)
            
            # ===== 1. 状态编码(detach 输入) =====
            s_t = self.state_encoder(x_t.detach())
            states.append(s_t)
            
            # ===== 2. 动作选择 =====
            if step < self.num_experts - 1:
                # 前两步:控制器决策
                # ✅ P0 修复:决策前检查 mask 是否有空行
                row_empty = (mask.sum(dim=1) == 0)
                if row_empty.any():
                    print(f"⚠️ Warning: Step {step}, {row_empty.sum().item()} samples have empty mask, resetting")
                    mask[row_empty] = True
                
                # 控制器决策
                a_t, log_p_t, ent_t, explore_mask = self.controller.sample_action(
                s_t, mask, temperature, training, epsilon=epsilon
            )
                
                # 记录 log_prob 和 entropy
                log_probs.append(log_p_t)
                entropies.append(ent_t)
                
                # ✅ 更新 mask (标记已选专家为不可选)
                mask[torch.arange(B, device=device), a_t] = False
            else:
                # ✅ 最后一步:修复后的自动选择逻辑
                remain = mask.sum(dim=1)  # (B,) 每个样本剩余专家数
                
                if not torch.all(remain == 1):
                    # 不满足预期(应该每行恰好剩 1 个)
                    print(f"⚠️ Warning: Last step, expected remain=1 for all samples")
                    print(f"  remain counts: {remain.unique(return_counts=True)}")
                    
                    # 修复异常情况
                    for b in range(B):
                        if remain[b] == 0:
                            # 全 False -> 强制选第一个(兜底策略)
                            mask[b, 0] = True
                        elif remain[b] > 1:
                            # 多个 True -> 只保留第一个 True
                            true_indices = mask[b].nonzero(as_tuple=True)[0]
                            mask[b, :] = False
                            mask[b, true_indices[0]] = True
                
                # ✅ 现在每行恰好一个 True,可以安全 argmax
                a_t = mask.long().argmax(dim=1)
            
            actions.append(a_t)
            
            # ===== 3. 执行专家 =====
            x_next = self._execute_expert_vectorized(x_t, a_t)
            x_t = x_next
            
            images.append(x_t.clone())
        
        # ========== 返回结果 ==========
        if return_trajectory:
            # ✅ P2: 将 masks_history 转换为 (B, num_steps) tensor
            masks_tensor = torch.stack(masks_history, dim=1)  # (B, num_steps, num_experts)
            
            trajectory = {
                'states': states,              # list of (B, state_dim)
                'actions': actions,            # list of (B,)
                'log_probs': log_probs,        # list of (B,), 长度=2
                'entropies': entropies,        # list of (B,), 长度=2
                'images': images,              # list of (B,3,H,W), 长度=4
                'masks': masks_tensor,         # ✅ (B, num_steps, num_experts) bool tensor
                'final_order': torch.stack(actions, dim=1)  # (B, 3)
            }
            return x_t, trajectory
        else:
            return x_t
    
    def _execute_expert_vectorized(self, x_t, a_t):
        """
        向量化执行专家(批量处理不同动作)
        
        Args:
            x_t: (B, 3, H, W) 当前状态
            a_t: (B,) 动作索引
        
        Returns:
            x_next: (B, 3, H, W) 执行后的状态
        """
        B = x_t.size(0)
        device = x_t.device
        
        x_next = torch.zeros_like(x_t)
        
        # 按专家分组执行
        for expert_id in range(self.num_experts):
            mask_i = (a_t == expert_id)
            
            if mask_i.any():
                x_next[mask_i] = self.experts.forward_single_module(
                    x_t[mask_i], 
                    expert_id
                )
        
        return x_next
    
    def forward_fixed_order(self, x, order):
        """
        固定顺序执行(用于验证/对比)
        
        Args:
            x: (B, 3, H, W) 输入图像
            order: int (0~5) 或 list [0,1,2] 或 Tensor (B,3)
        
        Returns:
            x_final: (B, 3, H, W) 最终输出
        """
        if isinstance(order, int):
            # 单个顺序 ID
            return self.experts.apply_order(x, order)
        elif isinstance(order, list):
            # 顺序列表
            out = x
            for expert_id in order:
                out = self.experts.forward_single_module(out, expert_id)
            return out
        elif isinstance(order, torch.Tensor):
            # 批量顺序
            return self._execute_batch_orders(x, order)
        else:
            raise ValueError(f"Unsupported order type: {type(order)}")
    
    def _execute_batch_orders(self, x, orders):
        """
        批量执行不同顺序(仅用于评估)
        
        ✅ P1 优化:分组执行,减少循环次数
        
        Args:
            x: (B, 3, H, W)
            orders: (B, 3) LongTensor
        
        Returns:
            outputs: (B, 3, H, W)
        """
        B = x.size(0)
        device = x.device
        
        # 收集所有唯一的顺序
        unique_orders = []
        order_to_indices = {}
        
        for b in range(B):
            order_tuple = tuple(orders[b].cpu().tolist())
            if order_tuple not in order_to_indices:
                unique_orders.append(order_tuple)
                order_to_indices[order_tuple] = []
            order_to_indices[order_tuple].append(b)
        
        # 按唯一顺序批量执行
        outputs = [None] * B
        
        for order_tuple in unique_orders:
            batch_indices = order_to_indices[order_tuple]
            x_group = x[batch_indices]
            
            # 执行顺序
            for expert_id in order_tuple:
                x_group = self.experts.forward_single_module(x_group, expert_id)
            
            # 写回结果
            for i, b in enumerate(batch_indices):
                outputs[b] = x_group[i:i+1]
        
        return torch.cat(outputs, dim=0)
    
    def get_order_statistics(self, orders):
        """
        统计顺序分布
        
        ⚠️ 注意:训练时不要频繁调用(会触发 GPU 同步)
        建议每 N 个 batch 统计一次
        
        Args:
            orders: (B, 3) LongTensor
        
        Returns:
            order_counts: dict, {order_id: count}
        """
        order_ids = encode_order(orders)
        
        order_counts = {}
        for order_id in order_ids.cpu().numpy():
            order_counts[int(order_id)] = order_counts.get(int(order_id), 0) + 1
        
        return order_counts
    
    def visualize_order_distribution(self, order_counts, total_samples):
        """
        可视化顺序分布
        
        Args:
            order_counts: dict, {order_id: count}
            total_samples: int, 总样本数
        """
        print("\n" + "="*50)
        print("Order Distribution:")
        print("="*50)
        
        expert_names = ['S', 'C', 'L']
        sorted_orders = sorted(order_counts.items(), key=lambda x: -x[1])
        
        for order_id, count in sorted_orders:
            order = ID_TO_ORDER[order_id]
            order_str = ' → '.join([expert_names[i] for i in order])
            percentage = 100 * count / total_samples
            
            bar_length = int(percentage / 2)
            bar = '█' * bar_length
            
            print(f"{order_str:10s} | {count:4d} ({percentage:5.1f}%) {bar}")
        
        print("="*50 + "\n")


# ========== 3. 工具函数 ==========
def get_order_name(order_id):
    """
    将 order_id 转换为可读名称
    
    Args:
        order_id: int (0~5)
    
    Returns:
        order_name: str, 如 "S → C → L"
    """
    expert_names = ['S', 'C', 'L']
    order = ID_TO_ORDER[order_id]
    return ' → '.join([expert_names[i] for i in order])


def compare_orders(executor, x, y, loss_fn):
    """
    对比所有 6 种固定顺序的性能
    
    ✅ P1 修复:兼容不同的 loss_fn 返回值格式
    
    Args:
        executor: DynamicCascadeExecutor 对象
        x: (B, 3, H, W) 输入图像
        y: (B, 3, H, W) 标签图像
        loss_fn: 损失函数
    
    Returns:
        results: dict, {order_id: loss_value}
    """
    results = {}
    
    with torch.no_grad():
        for order_id in range(6):
            pred = executor.forward_fixed_order(x, order_id)
            
            # ✅ 兼容不同返回值格式
            out = loss_fn(pred, y)
            
            if isinstance(out, dict):
                # 如果是字典,取 'total' 或第一个值
                loss = out.get('total', list(out.values())[0])
            elif isinstance(out, (tuple, list)):
                loss = out[0]  # 取第一个元素
            elif isinstance(out, torch.Tensor):
                loss = out.item()
            else:
                loss = float(out)
            
            results[order_id] = loss
    
    return results


def print_order_comparison(results):
    """
    打印顺序对比结果
    
    Args:
        results: dict, {order_id: loss_value}
    """
    print("\n" + "="*50)
    print("Fixed Order Comparison:")
    print("="*50)
    
    sorted_results = sorted(results.items(), key=lambda x: x[1])
    
    for rank, (order_id, loss) in enumerate(sorted_results, 1):
        order_name = get_order_name(order_id)
        print(f"{rank}. {order_name:10s} | Loss: {loss:.4f}")
    
    print("="*50 + "\n")


# ========== 测试代码(可选) ==========
if __name__ == '__main__':
    """
    简单测试各模块是否可运行
    """
    print("Testing dynamic_cascade.py modules...")
    
    # 测试 encode/decode
    print("\n1. Testing encode_order and decode_order...")
    test_orders = torch.tensor([
        [0, 1, 2],
        [2, 0, 1],
        [1, 2, 0]
    ])
    
    order_ids = encode_order(test_orders)
    print(f"  Orders: {test_orders.tolist()}")
    print(f"  IDs: {order_ids.tolist()}")
    
    decoded = decode_order(order_ids)
    print(f"  Decoded: {decoded.tolist()}")
    
    assert torch.all(decoded == test_orders), "Encode/decode mismatch!"
    print("  ✅ Encode/decode test passed!")
    
    # 测试 get_order_name
    print("\n2. Testing get_order_name...")
    for i in range(6):
        print(f"  Order {i}: {get_order_name(i)}")
    
    print("\n✅ All tests passed!")
