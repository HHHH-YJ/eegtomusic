"""MemoryBank 单元测试（A2，TDD）。直接从文件加载 memory_bank.py，不经 eegmusic 包，保持轻量。"""
import os
import sys
import importlib.util
import torch

_path = os.path.join(os.path.dirname(__file__), '..', 'src', 'eegmusic', 'models', 'memory_bank.py')
_spec = importlib.util.spec_from_file_location('memory_bank', _path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
MemoryBank = _mod.MemoryBank


def test_enqueue_fifo_and_ptr():
    mb = MemoryBank(dim=4, size=8)
    mb.queue.zero_()
    mb.enqueue(torch.ones(2, 4))
    assert int(mb.ptr.item()) == 2
    mb.enqueue(torch.ones(2, 4) * 2)
    assert int(mb.ptr.item()) == 4
    assert torch.allclose(mb.queue[0], torch.ones(4))     # 先入的在前
    assert torch.allclose(mb.queue[3], torch.ones(4) * 2)  # 后入的在后


def test_keys_with_queue_shape():
    mb = MemoryBank(dim=4, size=8)
    keys = mb.keys_with_queue(torch.randn(3, 4))
    assert keys.shape == (3 + 8, 4)


def test_wraparound_ptr():
    mb = MemoryBank(dim=2, size=4)
    mb.enqueue(torch.ones(3, 2))
    mb.enqueue(torch.ones(3, 2))   # 总 6 > size 4，应回绕
    assert int(mb.ptr.item()) == 6 % 4
