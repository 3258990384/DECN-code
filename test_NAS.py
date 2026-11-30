"""
test_phase2_infer_only_final_verbose.py
======================================
仅推理 + 完整可视化每一步动态路由选择（step1/step2/step3）与统计信息
- 读取 Phase2 checkpoint（3 experts + state_encoder + controller）
- 对 input_dir 推理，保存最终输出（可选保存每一步输出）
- 打印/统计：
  1) 每张图的三步选择序列（step-wise actions）
  2) 序列对应的 order_id / order_name（6种排列之一）
  3) 每一步选择的专家分布（step1/step2/step3 各自的 3-class 计数与百分比）
  4) 最终 order 分布（6-class 计数与百分比）
  5) 若 traj 里包含 probs/logits，会一并打印（兼容 key 名不同的情况）

注意：
- IDX2NAME 必须与训练时专家索引一致；若你训练定义为 0:S 1:C 2:L 则保持默认。
  若你训练定义不同（例如 0:S 1:L 2:C），请修改 IDX2NAME。
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
import random
import numpy as np
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image

from dataset import ImageDataset
from cascaded_experts import CascadedExperts
from NAS_Controller import StateEncoder, MultiStepController
from dynamic_cascade import DynamicCascadeExecutor, encode_order, get_order_name
from utils import save_image, torch_to_np


# ========= 重要：专家索引到名称映射（必须与训练一致）=========
# 默认假设：0=scatter(S), 1=color(C), 2=lowlight(L)
IDX2NAME = {0: "S", 1: "C", 2: "L"}
NAME2IDX = {v: k for k, v in IDX2NAME.items()}


class Config:
    ckpt_path = "./results/UIEB/trainUIEB_Phase2/checkpoints/phase2/best_24.02.pth"
    input_dir = "./dataset/UIEB/test/130-test-syn"
    batch_size = 1
    num_workers = 4
    temperature = 0.5

    save_dir = "./test/UIEB-best"
    save_intermediate = False  # True: 保存每一步输出
    debug_first_n = 5          # 前 N 张打印更详细的 tensor / probs 信息
    seed = 42
    device = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _to_list(x):
    """把 tensor/list/tuple/str/int 统一转成 python list"""
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().flatten().tolist()
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def _format_actions_to_names(actions_list):
    """actions_list 可能是 [0,2,1] 或 ['S','L','C'] 等，转成 ['S','L','C']"""
    out = []
    for a in actions_list:
        if isinstance(a, str):
            out.append(a)
        else:
            out.append(IDX2NAME.get(int(a), str(a)))
    return out


def _maybe_extract_step_actions(traj: dict):
    """
    尽可能从 traj 里解析出三步动作序列。
    优先：
      - traj['final_order'] (通常就是三步序列)
    兼容：
      - traj['actions'] / traj['chosen_expert'] (可能为 shape [B,3] 或 [3])
    返回：actions_list (len=3) 或 None
    """
    if not isinstance(traj, dict):
        return None

    # 1) 最可靠：final_order
    if "final_order" in traj:
        fo = _to_list(traj["final_order"])
        if fo is not None and len(fo) >= 3:
            return fo[:3]

    # 2) 兼容 actions
    for k in ["actions", "chosen_expert", "chosen_experts", "route", "routing"]:
        if k in traj:
            al = _to_list(traj[k])
            if al is None:
                continue
            # al 可能是 [B,3] flatten 后变成 [..]，batch=1 时通常是 3
            if len(al) >= 3:
                return al[:3]

    return None


def _maybe_extract_step_images(traj: dict):
    """
    兼容提取每一步的图像输出：
    - traj['images'] 通常是 [x0, x1, x2, x3]
    """
    if isinstance(traj, dict) and "images" in traj:
        imgs = traj["images"]
        if isinstance(imgs, (list, tuple)) and len(imgs) >= 2:
            return imgs
    return None


def load_phase2_checkpoint(ckpt_path: str, device: str):
    print(f"\n{'='*70}")
    print("Loading Phase2 Checkpoint")
    print(f"{'='*70}")
    print(f"Path: {ckpt_path}")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    print("✅ Checkpoint loaded")

    experts = CascadedExperts(freeze=False).to(device)
    experts.scatter_expert.load_state_dict(ckpt["scatter_expert"], strict=True)
    experts.color_expert.load_state_dict(ckpt["color_expert"], strict=True)
    experts.lowlight_expert.load_state_dict(ckpt["lowlight_expert"], strict=True)
    print("✅ Experts loaded")

    state_encoder = StateEncoder(cnn_dim=128, total_dim=256).to(device)
    controller = MultiStepController(state_dim=256, num_experts=3).to(device)

    state_encoder.load_state_dict(ckpt["state_encoder"], strict=True)
    controller.load_state_dict(ckpt["controller"], strict=True)
    print("✅ StateEncoder + Controller loaded")

    executor = DynamicCascadeExecutor(experts, state_encoder, controller)

    experts.eval()
    state_encoder.eval()
    controller.eval()

    meta = {
        "epoch": ckpt.get("epoch", None),
        "val_psnr": ckpt.get("val_psnr", None),
        "baseline_order": ckpt.get("baseline_order", None),
    }
    print(f"meta: {meta}")
    print(f"{'='*70}\n")
    return executor


def _print_distribution(title: str, counts_dict: dict, name_fn):
    total = int(sum(counts_dict.values()))
    print(f"\n{title}")
    print("-" * len(title))
    if total == 0:
        print("  (empty)")
        return
    for k in sorted(counts_dict.keys()):
        cnt = int(counts_dict[k])
        pct = 100.0 * cnt / total
        print(f"  {name_fn(k):>18s} : {cnt:6d} ({pct:6.2f}%)")
    print(f"  {'TOTAL':>18s} : {total:6d} (100.00%)")


@torch.no_grad()
def infer_only(executor: DynamicCascadeExecutor, loader: DataLoader, cfg: Config):
    os.makedirs(cfg.save_dir, exist_ok=True)
    out_final_dir = os.path.join(cfg.save_dir, "Final")
    os.makedirs(out_final_dir, exist_ok=True)

    out_step_dir = None
    if cfg.save_intermediate:
        out_step_dir = os.path.join(cfg.save_dir, "Steps")
        os.makedirs(out_step_dir, exist_ok=True)

    # ===== 统计：最终 order(6类) + 每一步 action(3类) =====
    final_order_counts = {i: 0 for i in range(6)}   # order_id:0..5
    step_counts = {
        1: {0: 0, 1: 0, 2: 0},  # step1 选哪个专家
        2: {0: 0, 1: 0, 2: 0},  # step2
        3: {0: 0, 1: 0, 2: 0},  # step3
    }

    # 可选：逐图记录（文件名 + step序列 + order_name）
    per_image_records = []

    print(f"\n{'='*70}")
    print("Starting Inference (Verbose Step-wise Routing)")
    print(f"{'='*70}\n")

    pbar = tqdm(loader, desc="Inference", ncols=110)

    for batch_idx, batch_data in enumerate(pbar):
        if len(batch_data) == 3:
            degraded, _, file_names = batch_data
        else:
            degraded, file_names = batch_data

        degraded = degraded.to(cfg.device)

        # 文件名处理
        if isinstance(file_names, (list, tuple)):
            img_name = file_names[0]
        else:
            img_name = str(file_names)

        if not img_name.lower().endswith((".png", ".jpg", ".jpeg")):
            img_name_out = f"{img_name}.png"
        else:
            img_name_out = img_name

        # ===== 前向 =====
        pred_dyn, traj = executor.forward_dynamic(
            degraded,
            temperature=cfg.temperature,
            training=False,
            return_trajectory=True
        )

        # ===== 解析三步动作 =====
        actions = _maybe_extract_step_actions(traj)
        if actions is None:
            actions = ["UNK", "UNK", "UNK"]
        actions = actions[:3]
        action_names = _format_actions_to_names(actions)

        # ===== 编码得到最终 order_id/order_name =====
        # encode_order 需要的是三步顺序（list），保持与训练一致
        try:
            order_id = int(encode_order(actions)[0].item())
            order_name = get_order_name(order_id)
        except Exception:
            order_id = -1
            order_name = "UNK"

        # ===== 统计累加 =====
        if order_id in final_order_counts:
            final_order_counts[order_id] += 1

        # step 统计：只有当 actions 是 0/1/2 或可转 int 时才记
        for si, a in enumerate(actions, start=1):
            try:
                ai = int(a) if not isinstance(a, str) else NAME2IDX.get(a, None)
                if ai is not None and ai in step_counts[si]:
                    step_counts[si][ai] += 1
            except Exception:
                pass

        per_image_records.append((img_name_out, " -> ".join(action_names), order_name))

        # ===== 进度条显示 =====
        pbar.set_postfix({"Order": order_name, "Seq": "-".join(action_names)})

        # ===== 打印：每张图的三步选择（最核心）=====
        print(f"[{batch_idx:04d}] {img_name_out} | steps: {' -> '.join(action_names)} | final: {order_name}")

        # ===== 额外调试信息（前 N 张）=====
        if batch_idx < cfg.debug_first_n:
            # 输入/输出张量范围
            print("  [Input]  shape:", tuple(degraded.shape),
                  "min:", float(degraded.min()), "max:", float(degraded.max()), "mean:", float(degraded.mean()))
            print("  [Output] shape:", tuple(pred_dyn.shape),
                  "min:", float(pred_dyn.min()), "max:", float(pred_dyn.max()), "mean:", float(pred_dyn.mean()),
                  "std:", float(pred_dyn.std()))

            # traj 里可能存在 probs/logits 等
            if isinstance(traj, dict):
                print("  [traj keys]:", sorted(list(traj.keys())))
                for k in ["step_probs", "probs", "policy_probs", "logits", "step_logits"]:
                    if k in traj:
                        v = traj[k]
                        if isinstance(v, torch.Tensor):
                            v = v.detach().cpu()
                            # 只打印 batch=1 的前几项，避免刷屏
                            print(f"  [traj.{k}] shape={tuple(v.shape)} first:", v.flatten()[:12].tolist())
                        else:
                            print(f"  [traj.{k}] type={type(v)} val={v}")

        # ===== 保存最终输出 =====
        pred_np = torch_to_np(pred_dyn[0])  # 你的 torch_to_np 若已处理 clamp/uint8，这里直接用
        save_image(img_name_out, pred_np, out_final_dir)

        # 验证保存（前 N 张）
        if batch_idx < cfg.debug_first_n:
            sp = os.path.join(out_final_dir, img_name_out)
            im = Image.open(sp)
            arr = np.array(im)
            print(f"  [Saved] path={sp} shape={arr.shape} dtype={arr.dtype} min={arr.min()} max={arr.max()} mean={arr.mean():.2f}")

        # ===== 可选：保存每一步中间结果 =====
        if cfg.save_intermediate:
            step_imgs = _maybe_extract_step_images(traj)
            if step_imgs is not None:
                step_dir = os.path.join(out_step_dir, os.path.splitext(img_name_out)[0])
                os.makedirs(step_dir, exist_ok=True)
                for si, im_t in enumerate(step_imgs):
                    # im_t: Tensor [B,C,H,W] or [C,H,W]
                    if isinstance(im_t, torch.Tensor) and im_t.dim() == 4:
                        im_np = torch_to_np(im_t[0])
                    elif isinstance(im_t, torch.Tensor) and im_t.dim() == 3:
                        im_np = torch_to_np(im_t)
                    else:
                        continue
                    save_image(f"step_{si}.png", im_np, step_dir)

    # ===== 推理结束：输出统计 =====
    # 1) 最终 order(6类)
    _print_distribution(
        title="Final Order Distribution (6 permutations)",
        counts_dict=final_order_counts,
        name_fn=lambda oid: get_order_name(oid) if oid in range(6) else "UNK"
    )

    # 2) 每一步 action(3类)
    for si in [1, 2, 3]:
        _print_distribution(
            title=f"Step {si} Expert Selection Distribution (3 experts)",
            counts_dict=step_counts[si],
            name_fn=lambda eid: IDX2NAME.get(eid, "UNK")
        )

    # 3) 保存逐图记录
    rec_path = os.path.join(cfg.save_dir, "per_image_orders.tsv")
    with open(rec_path, "w", encoding="utf-8") as f:
        f.write("image\tstep_sequence\tfinal_order\n")
        for img, seq, fo in per_image_records:
            f.write(f"{img}\t{seq}\t{fo}\n")

    print(f"\n{'='*70}")
    print("Inference Completed")
    print(f"Final outputs: {out_final_dir}")
    if cfg.save_intermediate:
        print(f"Step outputs:  {out_step_dir}")
    print(f"Per-image log: {rec_path}")
    print(f"{'='*70}\n")


def main():
    cfg = Config()
    set_seed(cfg.seed)

    print(f"\n{'='*70}")
    print("Phase 2 Inference (Verbose Step-wise Version)")
    print(f"{'='*70}")
    print(f"Checkpoint: {cfg.ckpt_path}")
    print(f"Input dir:  {cfg.input_dir}")
    print(f"Output dir: {cfg.save_dir}")
    print(f"Device:     {cfg.device}")
    print(f"Temp:       {cfg.temperature}")
    print(f"Save steps: {cfg.save_intermediate}")
    print(f"{'='*70}\n")

    transform_test = transforms.Compose([transforms.ToTensor()])

    # 仅推理：label_dir 传同目录以满足你的 ImageDataset 签名
    test_dataset = ImageDataset(
        input_dir=cfg.input_dir,
        label_dir=cfg.input_dir,
        transform=transform_test
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers
    )

    print(f"Dataset loaded: {len(test_dataset)} images\n")

    executor = load_phase2_checkpoint(cfg.ckpt_path, cfg.device)
    infer_only(executor, test_loader, cfg)

    print("All Done!")


if __name__ == "__main__":
    main()
