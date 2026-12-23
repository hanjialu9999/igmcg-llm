"""12-23 零风险 IO 优化：checkpoint 中 tied 词表权重只存一份（纯序列化去重，数值不变）。

验收点：
  - 构建时 embedding / output_head / controller.embedding 共享同一 Parameter
  - _cpu_offload / deep_cpu_copy 保留共享，且后者与在线权重隔离
  - torch.save → safe_torch_load 后三键共享同一 storage，数值逐位一致
  - save_final_model / save_checkpoint 端到端产出去重 checkpoint，可加载回模型
  - 旧格式（三份独立存储）checkpoint 仍可正常加载
"""
import ast
import sys
from pathlib import Path

import pytest
import torch

try:
    import torch_directml  # noqa: F401  提前注册 DML 后端
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.checkpoint import safe_torch_load
from models.model_config import ModelConfig
from models.transformer import TransformerModel
from models.utils import (_cpu_offload, deep_cpu_copy, state_dict_cpu,
                          save_checkpoint, save_final_model, verify_tied_dedup)

TIED_KEYS = ('embedding.weight', 'output_head.weight', 'controller.embedding.weight')


def _small_model(seed=42):
    torch.manual_seed(seed)
    mc = ModelConfig.from_dict({
        'vocab_size': 100, 'embedding_dim': 32, 'num_heads': 4, 'num_layers': 2,
        'hidden_dim': 64, 'max_seq_length': 64,
        'controller': True, 'controller_layers': 1, 'controller_chunk_scan': True,
    })
    return TransformerModel.from_config(mc)


def _storage_ptr(t):
    return t.untyped_storage().data_ptr()


def test_tied_keys_share_parameter_in_model():
    sd = _small_model().state_dict()
    for k in TIED_KEYS:
        assert k in sd
    ptrs = {_storage_ptr(sd[k]) for k in TIED_KEYS}
    assert len(ptrs) == 1


def test_cpu_offload_dedups_tied_storage():
    sd = _cpu_offload(_small_model().state_dict())
    assert len({_storage_ptr(sd[k]) for k in TIED_KEYS}) == 1
    for k in TIED_KEYS[1:]:
        assert torch.equal(sd[TIED_KEYS[0]], sd[k])


def test_deep_cpu_copy_isolated_from_online_and_deduped():
    m = _small_model()
    snap = deep_cpu_copy(m.state_dict())
    assert len({_storage_ptr(snap[k]) for k in TIED_KEYS}) == 1
    assert _storage_ptr(snap['embedding.weight']) != _storage_ptr(m.state_dict()['embedding.weight'])
    with torch.no_grad():
        m.embedding.weight.add_(1.0)
    assert not torch.equal(snap['embedding.weight'], m.state_dict()['embedding.weight'])
    assert torch.equal(snap['embedding.weight'], snap['output_head.weight'])


def test_save_load_tied_storage(tmp_path):
    m = _small_model()
    orig = {k: v.clone() for k, v in m.state_dict().items()}
    path = tmp_path / 'dedup.pt'
    torch.save({'model_state_dict': _cpu_offload(m.state_dict())}, path)

    ckpt = safe_torch_load(str(path))
    sd = ckpt['model_state_dict']
    assert len({_storage_ptr(sd[k]) for k in TIED_KEYS}) == 1
    for k, v in orig.items():
        assert torch.equal(sd[k], v)

    m2 = _small_model(seed=7)
    m2.load_state_dict(sd)
    for k, v in orig.items():
        assert torch.equal(m2.state_dict()[k], v)


def test_save_final_model_and_checkpoint_roundtrip(tmp_path):
    m = _small_model()
    orig = {k: v.clone() for k, v in m.state_dict().items()}
    vocab = type('V', (), {'word2idx': {}, 'idx2word': {},
                           '__len__': lambda self: 100,
                           'save': lambda self, p: None})()
    final_path, _ = save_final_model(m, vocab, str(tmp_path), {'vocab_size': 100})
    sd = safe_torch_load(final_path)['model_state_dict']
    assert len({_storage_ptr(sd[k]) for k in TIED_KEYS}) == 1
    for k, v in orig.items():
        assert torch.equal(sd[k], v)

    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    opt.step()
    ep_path = save_checkpoint(m, opt, 1, 1.23, str(tmp_path), 100, {'vocab_size': 100})
    sd2 = safe_torch_load(ep_path)['model_state_dict']
    assert len({_storage_ptr(sd2[k]) for k in TIED_KEYS}) == 1


def test_state_dict_cpu_dedups_and_isolates():
    m = _small_model()
    orig = {k: v.clone() for k, v in m.state_dict().items()}
    out = state_dict_cpu(m)
    snap = state_dict_cpu(m, copy=True)
    for sd in (out, snap):
        assert len({_storage_ptr(sd[k]) for k in TIED_KEYS}) == 1
        for k, v in orig.items():
            assert torch.equal(sd[k], v)
    assert _storage_ptr(snap['embedding.weight']) != _storage_ptr(out['embedding.weight'])
    with torch.no_grad():
        m.embedding.weight.add_(1.0)
    assert not torch.equal(snap['embedding.weight'], m.state_dict()['embedding.weight'])


def test_state_dict_cpu_on_dml_opaque_tensors():
    try:
        import torch_directml
        dev = torch_directml.device()
    except Exception:
        pytest.skip('DML 不可用')
    m = _small_model().to(dev)
    orig = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    sd = state_dict_cpu(m)
    snap = state_dict_cpu(m, copy=True)
    for d in (sd, snap):
        assert len({_storage_ptr(d[k]) for k in TIED_KEYS}) == 1
        for k, v in orig.items():
            assert torch.equal(d[k], v)
    assert _storage_ptr(snap['embedding.weight']) != _storage_ptr(sd['embedding.weight'])
    with torch.no_grad():
        m.embedding.weight.add_(1.0)
    assert not torch.equal(snap['embedding.weight'], m.state_dict()['embedding.weight'].cpu())


def test_legacy_triple_copy_checkpoint_still_loads(tmp_path):
    """旧检查点里三份词表独立存储，需照常加载进 tied 模型。"""
    m = _small_model()
    sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    w = sd['embedding.weight']
    sd['output_head.weight'] = w.clone()
    sd['controller.embedding.weight'] = w.clone()
    assert len({_storage_ptr(sd[k]) for k in TIED_KEYS}) == 3
    path = tmp_path / 'legacy.pt'
    torch.save({'model_state_dict': sd}, path)

    loaded = safe_torch_load(str(path))['model_state_dict']
    m2 = _small_model(seed=7)
    m2.load_state_dict(loaded)
    assert torch.equal(m2.state_dict()['embedding.weight'], w)
    assert torch.equal(m2.state_dict()['output_head.weight'], w)


def test_verify_tied_dedup_catches_duplicate_vocab():
    """防复发：tied 别名若被复制成独立存储，必须在保存前报错。"""
    m = _small_model()
    verify_tied_dedup(state_dict_cpu(m), m)
    bad = {k: v.clone() for k, v in m.state_dict().items()}
    with pytest.raises(RuntimeError, match='tied 权重未共享存储'):
        verify_tied_dedup(bad, m)


_ALLOWED_DEDUP = {'state_dict_cpu', '_cpu_offload', 'deep_cpu_copy'}


def _uses_dedup_helper(expr) -> bool:
    return any((isinstance(n, ast.Name) and n.id in _ALLOWED_DEDUP)
               or (isinstance(n, ast.Attribute) and n.attr in _ALLOWED_DEDUP)
               for n in ast.walk(expr))


def _validate_saved_dict(expr, assigns, path, lineno, seen=None):
    """校验 torch.save 的首参 dict 中模型权重是否经过去重 helper。"""
    if seen is None:
        seen = set()
    if id(expr) in seen:
        return
    seen.add(id(expr))
    if isinstance(expr, ast.Dict):
        for k, v in zip(expr.keys, expr.values):
            if isinstance(k, ast.Constant) and k.value in ('model_state_dict', 'model'):
                assert _uses_dedup_helper(v), (
                    f'{path}:{lineno} 保存 {k.value} 未走去重 helper '
                    f'({_ALLOWED_DEDUP})，会复发词表多副本')
        return
    if isinstance(expr, ast.Name):
        # 追踪同文件内对该变量的赋值（如 save_dict / _save_dict）
        for rhs in assigns.get(expr.id, []):
            _validate_saved_dict(rhs, assigns, path, lineno, seen)
        return
    assert _uses_dedup_helper(expr), (
        f'{path}:{lineno} torch.save 权重表达式未走去重 helper ({_ALLOWED_DEDUP})')


def test_all_production_torch_save_sites_use_dedup_helpers():
    """静态防回归：models/ 与 scripts/ 下所有 torch.save 权重必须经去重 helper。"""
    sites = 0
    for folder in ('models', 'scripts'):
        for path in sorted((ROOT / folder).rglob('*.py')):
            tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
            assigns = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            assigns.setdefault(target.id, []).append(node.value)
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == 'save'
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == 'torch' and node.args):
                    sites += 1
                    _validate_saved_dict(node.args[0], assigns, path.name, node.lineno)
    assert sites >= 5, '未扫到预期 torch.save 调用，防回归测试可能失效'
