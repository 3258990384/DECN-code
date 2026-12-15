"""
Dataset for Underwater Image Enhancement - 修改版
================================================

关键修改：
✅ 支持专家特定的数据增强模式
✅ 保留原始的输入/标签配对
✅ 训练时应用增强，验证/测试时使用原始数据
✅ 保留文件名返回功能

作者：[Your Name]  
日期：2026-01
"""

import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms

# 导入专家特定增强器
from augmentation import (
    ScatterAugmentation,
    ColorAugmentation,
    LowLightAugmentation
)


class ImageDataset(Dataset):
    """
    水下图像增强数据集（修改版）
    
    目录结构：
        dataset/
        ├── train/
        │   ├── input/   (退化图像或干净图像)
        │   └── label/   (ground truth)
        ├── val/
        │   ├── input/
        │   └── label/
        └── test/
            ├── input/
            └── label/
    
    新增参数：
        expert_mode (str): None | 'scatter' | 'color' | 'lowlight'
            - None: 使用原始input图像（验证/测试模式）
            - 'scatter': 对label应用雾化增强，得到输入
            - 'color': 对label应用色偏增强
            - 'lowlight': 对label应用低光增强
        
        use_label_as_clean (bool): 
            - True: label作为干净图像，input被忽略（用于Phase 1）
            - False: 使用input/label配对（用于有真实退化数据时）
    """
    
    def __init__(self, 
                 input_dir, 
                 label_dir, 
                 transform=None,
                 expert_mode=None,
                 use_label_as_clean=True):
        """
        Args:
            input_dir (str): 输入图像目录
            label_dir (str): 标签图像目录（GT）
            transform: 基础图像变换（resize, normalize等）
            expert_mode (str): 专家增强模式
            use_label_as_clean (bool): 是否用label作为干净图像源
        """
        self.input_dir = input_dir
        self.label_dir = label_dir
        self.transform = transform
        self.expert_mode = expert_mode
        self.use_label_as_clean = use_label_as_clean
        
        # 获取所有图像文件路径（按文件名排序）
        self.input_images = sorted(os.listdir(input_dir))
        self.label_images = sorted(os.listdir(label_dir))
        
        # 验证配对一致性
        assert len(self.input_images) == len(self.label_images), \
            f"Input和Label数量不匹配: {len(self.input_images)} vs {len(self.label_images)}"
        
        # 🔥 初始化专家特定增强器（仅在指定expert_mode时）
        if expert_mode == 'scatter':
            self.augmentor = ScatterAugmentation()
            print(f"✅ Dataset使用Scatter增强模式")
        elif expert_mode == 'color':
            self.augmentor = ColorAugmentation()
            print(f"✅ Dataset使用Color增强模式")
        elif expert_mode == 'lowlight':
            self.augmentor = LowLightAugmentation()
            print(f"✅ Dataset使用LowLight增强模式")
        elif expert_mode is None:
            self.augmentor = None
            print(f"✅ Dataset使用原始数据（无增强）")
        else:
            raise ValueError(f"Unknown expert_mode: {expert_mode}")
        
        print(f"✅ 加载了 {len(self.input_images)} 对图像")
    
    def __len__(self):
        return len(self.input_images)
    
    def __getitem__(self, idx):
        """
        返回：
        - degraded_image: 退化图像（可能是增强生成的）
        - clean_image: 干净图像（GT）
        - file_name: 文件名（用于保存结果）
        """
        # 加载图像
        input_image_path = os.path.join(self.input_dir, self.input_images[idx])
        label_image_path = os.path.join(self.label_dir, self.label_images[idx])
        
        input_image = Image.open(input_image_path).convert("RGB")
        label_image = Image.open(label_image_path).convert("RGB")
        
        # 应用基础变换（resize, totensor等）
        if self.transform:
            input_image = self.transform(input_image)  # [3, H, W], [0, 1]
            label_image = self.transform(label_image)  # [3, H, W], [0, 1]
        
        # 🔥 关键逻辑：根据模式决定最终的输入/标签
        if self.use_label_as_clean:
            # Phase 1模式：label作为干净图像
            clean_image = label_image
            
            if self.augmentor is not None:
                # 应用专家特定增强，生成退化图像
                # augmentor期望输入 [B, 3, H, W]，所以需要unsqueeze
                degraded_image = self.augmentor(clean_image.unsqueeze(0)).squeeze(0)
            else:
                # 验证/测试模式：使用原始input
                degraded_image = input_image
        else:
            # 有真实退化数据的模式
            degraded_image = input_image
            clean_image = label_image
        
        # 获取文件名（不含扩展名）
        file_name = os.path.basename(input_image_path).split('.')[0]
        
        return degraded_image, clean_image, file_name


# ========== 便捷函数 ==========

def get_dataloader(input_dir,
                   label_dir,
                   batch_size=8,
                   expert_mode=None,
                   use_label_as_clean=True,
                   num_workers=4,
                   shuffle=True,
                   image_size=256):
    """
    获取数据加载器（便捷函数）
    
    Args:
        input_dir (str): 输入图像目录
        label_dir (str): 标签图像目录
        batch_size (int): 批大小
        expert_mode (str): None | 'scatter' | 'color' | 'lowlight'
        use_label_as_clean (bool): 是否用label作为干净图像
        num_workers (int): 数据加载线程数
        shuffle (bool): 是否打乱
        image_size (int): 图像尺寸
    
    Returns:
        DataLoader
    """
    # 定义基础变换
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor()  # 自动归一化到 [0, 1]
    ])
    
    dataset = ImageDataset(
        input_dir=input_dir,
        label_dir=label_dir,
        transform=transform,
        expert_mode=expert_mode,
        use_label_as_clean=use_label_as_clean
    )
    
    from torch.utils.data import DataLoader
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(shuffle is True)  # 训练时drop最后一个不完整batch
    )


# ========== 测试代码 ==========

if __name__ == '__main__':
    print("="*60)
    print("Dataset 测试")
    print("="*60)
    
    # 🔥 修改为你的实际路径
    test_input_dir = '/path/to/your/dataset/train/input'
    test_label_dir = '/path/to/your/dataset/train/label'
    
    if not os.path.exists(test_input_dir):
        print("⚠️  测试路径不存在，创建模拟数据进行测试...")
        
        # 创建临时测试目录
        import tempfile
        import shutil
        
        temp_dir = tempfile.mkdtemp()
        test_input_dir = os.path.join(temp_dir, 'input')
        test_label_dir = os.path.join(temp_dir, 'label')
        
        os.makedirs(test_input_dir)
        os.makedirs(test_label_dir)
        
        # 创建5张模拟图像
        for i in range(5):
            img = Image.new('RGB', (256, 256), color=(100, 150, 200))
            img.save(os.path.join(test_input_dir, f'img_{i:03d}.png'))
            img.save(os.path.join(test_label_dir, f'img_{i:03d}.png'))
        
        print(f"✅ 创建临时测试数据于: {temp_dir}")
    
    # 测试不同的expert_mode
    for mode in [None, 'scatter', 'color', 'lowlight']:
        print(f"\n{'='*60}")
        print(f"测试 expert_mode = {mode}")
        print(f"{'='*60}")
        
        try:
            loader = get_dataloader(
                input_dir=test_input_dir,
                label_dir=test_label_dir,
                batch_size=2,
                expert_mode=mode,
                use_label_as_clean=True,
                num_workers=0,  # 测试时用单线程
                shuffle=False,
                image_size=256
            )
            
            # 获取一个batch
            degraded, clean, file_names = next(iter(loader))
            
            print(f"Batch信息:")
            print(f"  degraded shape: {degraded.shape}")
            print(f"  clean shape: {clean.shape}")
            print(f"  degraded range: [{degraded.min():.3f}, {degraded.max():.3f}]")
            print(f"  clean range: [{clean.min():.3f}, {clean.max():.3f}]")
            print(f"  file_names: {file_names}")
            
            # 检查增强效果
            if mode is not None:
                diff = (degraded - clean).abs().mean().item()
                print(f"  degraded与clean的平均差异: {diff:.4f}")
                assert diff > 0.01, f"增强未生效（差异过小）"
            
            print(f"✅ {mode} 模式测试通过")
        
        except Exception as e:
            print(f"❌ {mode} 模式测试失败: {e}")
    
    # 清理临时文件
    if 'temp_dir' in locals():
        shutil.rmtree(temp_dir)
        print(f"\n✅ 清理临时文件")
    
    print("\n" + "="*60)
    print("所有测试完成！")
    print("="*60)
