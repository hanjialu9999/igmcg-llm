from __future__ import annotations

import os
import glob
import json
import yaml
from typing import Any, Dict, Optional
import logging
import sys
import functools
import numpy as np
import torch


def get_logger(name: str = "igmcg") -> logging.Logger:
    """返回统一配置的 logger（首次调用配置 root handler，避免重复输出）。"""
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
    return logger


class IGMCGError(Exception):
    """用户级错误：配合 cli_guard 捕获后打印清晰信息并以非 0 退出。"""
    pass


def cli_guard(func):
    """装饰器：统一捕获 main() 异常，打印清晰信息并以非 0 退出。

    替代零散的 try/except：用户级 IGMCGError 与常见 IO/配置/运行时错误给 [ERROR]，
    其余异常给 [FATAL]；SystemExit / KeyboardInterrupt 透传（不影响 argparse 与 Ctrl-C）。
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except IGMCGError as e:
            print(f"[ERROR] {e}", file=sys.stderr)
            sys.exit(1)
        except (FileNotFoundError, KeyError, ValueError, yaml.YAMLError, RuntimeError) as e:
            print(f"[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
            sys.exit(1)
        except Exception as e:
            print(f"[FATAL] {type(e).__name__}: {e}", file=sys.stderr)
            sys.exit(1)
    return wrapper


def _tensor_view_key(t: torch.Tensor):
    """唯一标识一个张量视图（存储 + 偏移 + 形状/步幅），用于 tied 权重去重。

    state_dict() 中 tied 权重是「同一 storage、不同 Tensor 对象」，因此不能用 id(t)；
    按存储+视图去重可覆盖 CPU/CUDA 源，且不同 view 不会误共用。
    DML 的 OpaqueTensorImpl 无 storage/data_ptr，此时退化为 id(t)（不会抛错）。
    """
    if t.device.type != 'cpu' and t.device.type != 'cuda':
        return ('opaque', str(t.device), id(t))
    try:
        st = t.untyped_storage()
        return (str(t.device), st.data_ptr(), st.size(),
                t.storage_offset(), tuple(t.shape), tuple(t.stride()))
    except (NotImplementedError, RuntimeError):
        return ('opaque', str(t.device), id(t))


def _cpu_offload(obj, _memo=None):
    """递归把任意嵌套结构中的张量搬到 CPU，并把 numpy 数组/标量转为 torch 张量或原生类型
    （用于保存可移植 checkpoint：避免 pickle 中出现 numpy 反序列化全局符号）。

    12-23：同一底层存储视图在单次转换中只做一次 .cpu()，让 tied 权重（embedding /
    output_head / controller.embedding）在 checkpoint 中共享同一份 CPU 存储，
    torch.save 只会写一份数据；不改变任何数值，旧 checkpoint 照常加载。
    """
    if _memo is None:
        _memo = {}
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(obj)).cpu()
    if isinstance(obj, np.generic):
        return obj.item()
    if hasattr(obj, 'detach') and hasattr(obj, 'cpu'):
        key = _tensor_view_key(obj) if isinstance(obj, torch.Tensor) else None
        if key is None:
            return obj.detach().cpu()
        if key not in _memo:
            _memo[key] = obj.detach().cpu()
        return _memo[key]
    if isinstance(obj, dict):
        return {k: _cpu_offload(v, _memo) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cpu_offload(v, _memo) for v in obj)
    return obj


def deep_cpu_copy(obj, _memo=None):
    """与 _cpu_offload 同样的递归/去重语义，但每个唯一张量视图强制拷贝一份独立 CPU 存储。

    用于训练快照与 best_state：既保证快照与在线权重隔离（Sleep 原地更新不污染回滚基线），
    又保留 tied 权重之间的共享，避免内存中多存两份词表副本。
    """
    if _memo is None:
        _memo = {}
    if isinstance(obj, np.ndarray):
        return obj.copy()  # 与 _cpu_offload 对齐：快照不得与外部共享 numpy 存储
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        key = _tensor_view_key(obj)
        if key not in _memo:
            _memo[key] = obj.detach().to('cpu', copy=True)
        return _memo[key]
    if isinstance(obj, dict):
        return {k: deep_cpu_copy(v, _memo) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(deep_cpu_copy(v, _memo) for v in obj)
    return obj


def _tied_state_aliases(model: torch.nn.Module):
    """返回 state_dict 中指向同一 Parameter 的别名键映射 {alias_key: primary_key}。

    named_parameters 必须 remove_duplicate=False：DML 张量是 OpaqueTensorImpl、
    无 storage/data_ptr，无法从张量本身识别 tied 关系，只有 Parameter 身份可靠。
    """
    primary = {}
    alias = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        pid = id(p)
        if pid in primary:
            alias[name] = primary[pid]
        else:
            primary[pid] = name
    return alias


def verify_tied_dedup(sd: dict, model: torch.nn.Module) -> None:
    """防复发硬校验：tied 别名键在导出的 CPU state_dict 中必须指向同一份存储。

    若不共享（例如未来有人绕过 state_dict_cpu 直接 .clone() 词表），立即抛错，
    避免 silent 多存 2 份词表（r100a 旧 ckpt 即因此多占 23.3MB）。
    只在保存时调用一次，开销仅遍历 tied 别名键（通常为 2~3 个）。
    """
    alias = _tied_state_aliases(model)
    for k, pk in alias.items():
        if k not in sd or pk not in sd:
            continue  # 兼容裁剪过的 state_dict（如只取部分键的诊断脚本）
        a, b = sd[k], sd[pk]
        if a is b:
            continue
        try:
            same = a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
        except (NotImplementedError, RuntimeError):
            same = False  # DML OpaqueTensorImpl 无 storage：对象不同即视为未去重
        if not same:
            raise RuntimeError(
                f'[dedup] tied 权重未共享存储：{k} 与 {pk} 将重复保存整份词表，'
                f'请改用 state_dict_cpu()/deep_cpu_copy()')


def state_dict_cpu(model: torch.nn.Module, copy: bool = False):
    """模型 state_dict 转 CPU，并按 Parameter 身份去重 tied 权重（零数值风险）。

    copy=False 用于保存 checkpoint（.cpu()，与 _cpu_offload 一致）；
    copy=True 用于快照/best_state（强制独立 CPU 存储，与在线权重隔离）。
    """
    sd = model.state_dict()
    alias = _tied_state_aliases(model)
    memo = {}
    convert = (lambda v: deep_cpu_copy(v, memo)) if copy else (lambda v: _cpu_offload(v, memo))
    out = {}
    for k, v in sd.items():
        pk = alias.get(k)
        out[k] = out[pk] if pk is not None and pk in out else convert(v)
    verify_tied_dedup(out, model)
    return out


def optimizer_param_groups(model: torch.nn.Module, weight_decay: float):
    """给优化器的参数（10-20）：weight_decay>0 时 1 维参数（bias、各类 norm 的 weight）与
    nn.Embedding.weight 放进 weight_decay=0 的组，其余照常衰减；weight_decay=0 时返回
    model.parameters() 单组 = 旧行为（旧 checkpoint 的 optimizer_state_dict 照常加载）。"""
    if not weight_decay:
        return model.parameters()
    emb = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Embedding)}
    decay, no_decay = [], []
    for p in model.parameters():
        (no_decay if p.ndim < 2 or id(p) in emb else decay).append(p)
    return [g for g in ({'params': decay, 'weight_decay': float(weight_decay)},
                        {'params': no_decay, 'weight_decay': 0.0}) if g['params']]


def load_optimizer_state(optimizer: torch.optim.Optimizer, state: Dict, device) -> bool:
    """resume 时恢复优化器状态并搬到 device；参数分组与 checkpoint 不一致（如改了
    weight_decay 导致单组 / 两组切换）时打印警告、跳过（动量从零开始），返回是否已恢复。"""
    try:
        optimizer.load_state_dict(state)
    except ValueError as e:
        print(f"[Resume][WARN] 优化器状态与当前参数分组不一致，未恢复（{e}）")
        return False
    for st in optimizer.state.values():
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                st[k] = v.to(device)
    return True


def save_checkpoint(model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer,
                    epoch: int,
                    best_loss: float,
                    checkpoint_dir: str,
                    vocab_size: int,
                    model_config: Optional[Dict] = None,
                    scaler: Optional[object] = None,
                    global_step: Optional[int] = None) -> str:
    """
    Save model checkpoint with separate config YAML for weights_only=True compatibility.

    Args:
        model: The model to save
        optimizer: The optimizer to save
        epoch: Current epoch number
        best_loss: Best loss achieved so far
        checkpoint_dir: Directory to save checkpoint
        vocab_size: Vocabulary size
        model_config: Model configuration dict (saved as separate YAML)
        global_step: 累计有效步（跨 epoch 计数，供 resume 后 LR/退火连续）。None 时不存（兼容旧调用）。

    Returns:
        Path to saved checkpoint
    """
    checkpoint_path = os.path.join(checkpoint_dir, f'model_epoch_{epoch}.pt')
    # 保存为 CPU 张量，保证在任意设备（含 DML/CUDA）上都能用 weights_only=True 加载
    save_dict = {
        'epoch': epoch,
        'model_state_dict': state_dict_cpu(model),
        'optimizer_state_dict': _cpu_offload(optimizer.state_dict()),
        'best_loss': best_loss,
        'vocab_size': vocab_size,
    }
    if global_step is not None:
        save_dict['global_step'] = global_step
    if scaler is not None:
        save_dict['scaler_state_dict'] = scaler.state_dict()
    torch.save(save_dict, checkpoint_path)

    # Save config separately for weights_only=True compatibility
    if model_config is not None:
        config_path = os.path.join(checkpoint_dir, f'model_epoch_{epoch}_config.yaml')
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(model_config, f, allow_unicode=True)

    print(f"Checkpoint saved at {checkpoint_path}")
    return checkpoint_path


def cleanup_old_checkpoints(checkpoint_dir: str, keep_last_n: int = 5):
    """Clean up old checkpoints, keep only the best model and last N epochs."""
    # 防御非数字文件名（如 model_epoch_final.pt）：isdigit 过滤后再排序，避免 int() 崩溃
    def _epoch_num(p: str) -> int:
        name = os.path.basename(p).split('_')[-1].split('.')[0]
        return int(name) if name.isdigit() else -1
    epoch_files = sorted(glob.glob(os.path.join(checkpoint_dir, 'model_epoch_*.pt')),
                        key=_epoch_num)

    if len(epoch_files) <= keep_last_n:
        print(f"Found {len(epoch_files)} checkpoint(s). No cleanup needed (keep_last_n={keep_last_n})")
        return

    files_to_delete = epoch_files[:-keep_last_n]
    deleted_count = 0
    for file_path in files_to_delete:
        try:
            os.remove(file_path)
            # Also remove corresponding config YAML（只去末尾 .pt，避免误伤路径中含 .pt 的目录）
            config_path = file_path[:-3] + '_config.yaml'
            if os.path.exists(config_path):
                os.remove(config_path)
            deleted_count += 1
            print(f"Removed: {os.path.basename(file_path)}")
        except Exception as e:
            print(f"Failed to remove {file_path}: {e}")

    print(f"\n✅ Cleanup complete: Deleted {deleted_count} old checkpoint(s)")
    print(f"   Kept last {keep_last_n} checkpoint(s) and final_model.pt")


def backup_existing_checkpoints(checkpoint_dir: str, backup_root: Optional[str] = None,
                                project_root: Optional[str] = None) -> Optional[str]:
    """Backup existing checkpoints before training starts."""
    if backup_root is None:
        if project_root is None:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        backup_root = os.path.join(project_root, 'archive_unused', 'checkpoints_backup')

    if not os.path.isdir(checkpoint_dir) or not os.listdir(checkpoint_dir):
        print("No existing checkpoints to back up; skipping backup.")
        return None

    os.makedirs(backup_root, exist_ok=True)
    base = os.path.basename(os.path.normpath(checkpoint_dir))
    dest = os.path.join(backup_root, base)
    n = 0
    while os.path.exists(dest):
        n += 1
        dest = os.path.join(backup_root, f"{base}_{n}")

    import shutil
    shutil.copytree(checkpoint_dir, dest)
    print(f"Backed up existing checkpoints -> {dest}")
    return dest


def save_final_model(model: torch.nn.Module,
                     vocab: Any,
                     checkpoint_dir: str,
                     model_config: Optional[Dict] = None) -> tuple:
    """
    Save final model and vocabulary.

    Returns:
        Tuple of (final_model_path, vocab_path)
    """
    final_model_path = os.path.join(checkpoint_dir, 'final_model.pt')
    # 保存为 CPU 张量，保证在任意设备上都能用 weights_only=True 加载
    torch.save({
        'model_state_dict': state_dict_cpu(model),
        'vocab_size': len(vocab),
    }, final_model_path)

    if model_config is not None:
        config_path = os.path.join(checkpoint_dir, 'final_model_config.yaml')
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(model_config, f, allow_unicode=True)

    vocab_path = os.path.join(checkpoint_dir, 'vocab.json')
    # 10-20：分词器自带 save() 就用它（写 char/pretok/merges；此前手写只有词表，
    # load_vocab 读回成 BPETokenizer、merges 为空，pretok=2 的 r53 被还原成小写去空格）。
    if hasattr(vocab, 'save'):
        vocab.save(vocab_path)
    else:
        vocab_data = {
            'word2idx': vocab.word2idx,
            'idx2word': {str(k): v for k, v in vocab.idx2word.items()},
        }
        # 兜底兼容手写 vocab：写出 special_tokens，供 load_vocab 恢复
        _st = getattr(vocab, 'special_tokens', None)
        if _st is not None:
            vocab_data['special_tokens'] = list(_st)
        with open(vocab_path, 'w', encoding='utf-8') as f:
            json.dump(vocab_data, f, ensure_ascii=False, indent=2)

    print(f"\nTraining completed!")
    print(f"Final model saved at {final_model_path}")
    print(f"Vocab saved at {vocab_path}")
    return final_model_path, vocab_path