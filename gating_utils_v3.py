import torch
import random
import numpy as np
import collections


def set_seed(seed):
    """设置随机种子，确保可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_random_states():
    """获取当前随机状态，用于checkpoint"""
    return {
        'python_random': random.getstate(),
        'numpy_random': np.random.get_state(),
        'torch_random': torch.get_rng_state(),
        'torch_cuda_random': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    }


def set_random_states(states):
    """恢复随机状态"""
    if states:
        random.setstate(states['python_random'])
        np.random.set_state(states['numpy_random'])
        
        torch_random = states['torch_random']
        if not isinstance(torch_random, torch.ByteTensor):
            torch_random = torch_random.cpu()
            if torch_random.dtype != torch.uint8:
                torch_random = torch_random.to(torch.uint8)
            torch_random = torch.ByteTensor(torch_random)
        
        torch.set_rng_state(torch_random)
        
        if states['torch_cuda_random'] is not None and torch.cuda.is_available():
            cuda_states = states['torch_cuda_random']
            for i, cuda_state in enumerate(cuda_states):
                if not isinstance(cuda_state, torch.ByteTensor):
                    cuda_state = cuda_state.cpu()
                    if cuda_state.dtype != torch.uint8:
                        cuda_state = cuda_state.to(torch.uint8)
                    cuda_states[i] = torch.ByteTensor(cuda_state)
            torch.cuda.set_rng_state_all(cuda_states)


def compute_gradient_norm(model):
    """计算模型梯度总范数，用于监控vanishing/exploding"""
    total_norm = 0.0
    param_count = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
            param_count += 1
    
    return total_norm ** (1. / 2) if param_count > 0 else 0.0


def get_gradients_debug(model, name="Model", step=None):
    """提取梯度列表，用于调试（e.g., conflict计算）"""
    gradients = []
    for param_name, param in model.named_parameters():
        if param.grad is not None:
            gradients.append(param.grad.clone().detach())
    return gradients


# ========== 元学习状态管理（兼容新旧版本）==========

def save_meta_controller_state(meta_controller):
    """
    完整保存元学习控制器状态（兼容新旧版本）
    
    包括：
    - 模型参数
    - 优化器状态
    - 历史记录
    - 缓存数据
    - 新增属性（smooth_psnr, recent_psnr等）
    
    Returns:
        dict: 完整状态字典
    """
    state = {
        # 模型参数
        'model_state_dict': meta_controller.state_dict(),
        
        # 优化器状态
        'optimizer_state_dict': meta_controller.optimizer.state_dict(),
        
        # 必有的历史记录
        'performance_history': list(meta_controller.performance_history),
        
        # 统计信息
        'total_updates': getattr(meta_controller, 'total_updates', 0),
        'total_steps': getattr(meta_controller, 'total_steps', 0),
    }
    
    # ========== 可选属性（兼容性检查）==========
    
    # 旧版本的历史记录
    if hasattr(meta_controller, 'conflict_history'):
        state['conflict_history'] = list(meta_controller.conflict_history)
    
    if hasattr(meta_controller, 'correlation_history'):
        state['correlation_history'] = list(meta_controller.correlation_history)
    
    # 新版本的平滑PSNR
    if hasattr(meta_controller, 'smooth_psnr'):
        state['smooth_psnr'] = meta_controller.smooth_psnr
    
    if hasattr(meta_controller, 'recent_psnr'):
        state['recent_psnr'] = list(meta_controller.recent_psnr)
    
    # On-policy 缓存
    if hasattr(meta_controller, 'cached_log_probs') and meta_controller.cached_log_probs:
        state['cached_log_probs'] = [lp.detach().cpu() for lp in meta_controller.cached_log_probs]
    
    if hasattr(meta_controller, 'cached_states') and meta_controller.cached_states:
        state['cached_states'] = [s.detach().cpu() for s in meta_controller.cached_states]
    
    if hasattr(meta_controller, 'cached_actions'):
        state['cached_actions'] = meta_controller.cached_actions.copy() if isinstance(
            meta_controller.cached_actions, list) else list(meta_controller.cached_actions)
    
    if hasattr(meta_controller, 'cached_rewards'):
        state['cached_rewards'] = meta_controller.cached_rewards.copy() if isinstance(
            meta_controller.cached_rewards, list) else list(meta_controller.cached_rewards)
    
    # 新版本的奖励统计
    if hasattr(meta_controller, 'recent_rewards'):
        state['recent_rewards'] = list(meta_controller.recent_rewards)
    
    # 策略统计
    if hasattr(meta_controller, 'strategy_counts'):
        state['strategy_counts'] = meta_controller.strategy_counts.copy()
    
    # 元信息
    state['history_len'] = meta_controller.history_len
    state['verbose'] = meta_controller.verbose
    
    return state


def load_meta_controller_state(meta_controller, state, device='cuda'):
    """
    完整恢复元学习控制器状态（兼容新旧版本）
    
    Args:
        meta_controller: 元学习控制器实例
        state: 保存的状态字典
        device: 设备 ('cuda' or 'cpu')
    
    Returns:
        bool: 是否成功加载
    """
    if not state:
        print("[WARNING] 元学习状态为空，跳过恢复")
        return False
    
    try:
        # 1. 恢复模型参数
        if 'model_state_dict' in state:
            meta_controller.load_state_dict(state['model_state_dict'], strict=False)
            meta_controller.to(device)
            print("[✓] 元学习模型参数已恢复")
        
        # 2. 恢复优化器状态
        if 'optimizer_state_dict' in state:
            try:
                meta_controller.optimizer.load_state_dict(state['optimizer_state_dict'])
                print("[✓] 元学习优化器状态已恢复")
            except Exception as e:
                print(f"[WARNING] 无法加载优化器状态: {e}，将重新初始化")
        
        # 3. 恢复必有的性能历史
        if 'performance_history' in state:
            meta_controller.performance_history.clear()
            for val in state['performance_history']:
                meta_controller.performance_history.append(val)
            print(f"[✓] 性能历史已恢复 ({len(meta_controller.performance_history)} 条)")
        
        # ========== 可选属性恢复（兼容性检查）==========
        
        # 旧版本的历史记录
        if hasattr(meta_controller, 'conflict_history') and 'conflict_history' in state:
            meta_controller.conflict_history.clear()
            for val in state['conflict_history']:
                meta_controller.conflict_history.append(val)
            print(f"[✓] 冲突历史已恢复 ({len(meta_controller.conflict_history)} 条)")
        
        if hasattr(meta_controller, 'correlation_history') and 'correlation_history' in state:
            meta_controller.correlation_history.clear()
            for val in state['correlation_history']:
                meta_controller.correlation_history.append(val)
            print(f"[✓] 相关性历史已恢复 ({len(meta_controller.correlation_history)} 条)")
        
        # 新版本的平滑PSNR
        if hasattr(meta_controller, 'smooth_psnr') and 'smooth_psnr' in state:
            meta_controller.smooth_psnr = state['smooth_psnr']
            print(f"[✓] 平滑PSNR已恢复: {meta_controller.smooth_psnr:.4f}")
        
        if hasattr(meta_controller, 'recent_psnr') and 'recent_psnr' in state:
            meta_controller.recent_psnr.clear()
            for val in state['recent_psnr']:
                meta_controller.recent_psnr.append(val)
            print(f"[✓] 最近PSNR已恢复 ({len(meta_controller.recent_psnr)} 条)")
        
        # On-policy 缓存
        if hasattr(meta_controller, 'cached_log_probs') and 'cached_log_probs' in state:
            if state['cached_log_probs']:
                meta_controller.cached_log_probs = [
                    lp.to(device) for lp in state['cached_log_probs']
                ]
                print(f"[✓] Log probs 缓存已恢复 ({len(meta_controller.cached_log_probs)} 条)")
        
        if hasattr(meta_controller, 'cached_states') and 'cached_states' in state:
            if state['cached_states']:
                meta_controller.cached_states = [
                    s.to(device) for s in state['cached_states']
                ]
                print(f"[✓] 状态缓存已恢复 ({len(meta_controller.cached_states)} 条)")
        
        if hasattr(meta_controller, 'cached_actions') and 'cached_actions' in state:
            meta_controller.cached_actions = state['cached_actions'].copy()
            print(f"[✓] 动作缓存已恢复 ({len(meta_controller.cached_actions)} 条)")
        
        if hasattr(meta_controller, 'cached_rewards') and 'cached_rewards' in state:
            meta_controller.cached_rewards = state['cached_rewards'].copy()
            print(f"[✓] 奖励缓存已恢复 ({len(meta_controller.cached_rewards)} 条)")
        
        # 新版本的奖励统计
        if hasattr(meta_controller, 'recent_rewards') and 'recent_rewards' in state:
            meta_controller.recent_rewards.clear()
            for val in state['recent_rewards']:
                meta_controller.recent_rewards.append(val)
            print(f"[✓] 最近奖励已恢复 ({len(meta_controller.recent_rewards)} 条)")
        
        # 策略统计
        if hasattr(meta_controller, 'strategy_counts') and 'strategy_counts' in state:
            meta_controller.strategy_counts = state['strategy_counts'].copy()
            print(f"[✓] 策略统计已恢复")
        
        # 统计信息
        if 'total_updates' in state and hasattr(meta_controller, 'total_updates'):
            meta_controller.total_updates = state['total_updates']
            print(f"[✓] 累计更新次数: {meta_controller.total_updates}")
        
        if 'total_steps' in state and hasattr(meta_controller, 'total_steps'):
            meta_controller.total_steps = state['total_steps']
            print(f"[✓] 累计步数: {meta_controller.total_steps}")
        
        print("[✅] 元学习控制器完整状态恢复成功！")
        return True
        
    except Exception as e:
        print(f"[ERROR] 元学习状态恢复失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_meta_controller_state(meta_controller):
    """
    验证元学习控制器状态完整性（兼容新旧版本）
    """
    print("\n[验证] 元学习控制器状态:")
    print(f"  • 性能历史: {len(meta_controller.performance_history)} 条")
    
    # 旧版本属性
    if hasattr(meta_controller, 'conflict_history'):
        print(f"  • 冲突历史: {len(meta_controller.conflict_history)} 条")
    
    if hasattr(meta_controller, 'correlation_history'):
        print(f"  • 相关性历史: {len(meta_controller.correlation_history)} 条")
    
    # 新版本属性
    if hasattr(meta_controller, 'smooth_psnr'):
        print(f"  • 平滑PSNR: {meta_controller.smooth_psnr:.4f if meta_controller.smooth_psnr else 'None'}")
    
    if hasattr(meta_controller, 'recent_psnr'):
        print(f"  • 最近PSNR: {len(meta_controller.recent_psnr)} 条")
    
    # 缓存状态
    if hasattr(meta_controller, 'cached_log_probs'):
        print(f"  • Log probs 缓存: {len(meta_controller.cached_log_probs)} 条")
    
    if hasattr(meta_controller, 'cached_states'):
        print(f"  • 状态缓存: {len(meta_controller.cached_states)} 条")
    
    if hasattr(meta_controller, 'cached_actions'):
        print(f"  • 动作缓存: {len(meta_controller.cached_actions)} 条")
    
    if hasattr(meta_controller, 'cached_rewards'):
        print(f"  • 奖励缓存: {len(meta_controller.cached_rewards)} 条")
    
    # 统计信息
    if hasattr(meta_controller, 'total_updates'):
        print(f"  • 累计更新次数: {meta_controller.total_updates}")
    
    if hasattr(meta_controller, 'total_steps'):
        print(f"  • 累计步数: {meta_controller.total_steps}")
    
    # 策略统计
    if hasattr(meta_controller, 'strategy_counts'):
        print(f"  • 策略统计:")
        for name, count in meta_controller.strategy_counts.items():
            print(f"     - {name}: {count} 次")
    
    # 检查最近的性能值
    if meta_controller.performance_history:
        recent_perf = list(meta_controller.performance_history)[-3:]
        print(f"  • 最近性能: {recent_perf}")
