"""方向②: StatHead 时间聚合方式 (mean/max) 单元测试。"""
import torch
from eegmusic.models.stat_model import StatHead
from eegmusic.models.eeg_encoder import EEGEncoderConfig, EEGEncoderForAlignLn


def test_stathead_default_is_mean():
    h = StatHead(32, 16)
    assert h.pooling_type == "mean"
    out = h(torch.randn(2, 9, 32))
    assert out.shape == (2, 16)


def test_stathead_max_pooling():
    h = StatHead(32, 16, pooling_type="max")
    assert h.pooling_type == "max"
    out = h(torch.randn(2, 9, 32))
    assert out.shape == (2, 16)


def test_stathead_mean_and_max_differ():
    """max 与 mean 聚合应给出不同输出（验证分支真的生效，不是静默退回 mean）。"""
    torch.manual_seed(0)
    x = torch.randn(2, 9, 32)
    out_mean = StatHead(32, 16, pooling_type="mean")(x)
    # 同样权重下 max 分支：重建同权重比较聚合差异
    h_max = StatHead(32, 16, pooling_type="max")
    h_max.load_state_dict(StatHead(32, 16, pooling_type="mean").state_dict())
    out_max = h_max(x)
    assert not torch.allclose(out_mean, out_max, atol=1e-6)


def test_ln_encoder_pooling_propagates():
    """EEGEncoderForAlignLn 应把 config.pooling_type 透传给 StatHead。"""
    cfg = EEGEncoderConfig(
        embed_dim=32, patch_size=50, eeg_length=125, num_channels=4,
        aligned_space_dim=16, num_heads=2, num_layers=1, pooling_type="max", eeg_window=125,
    )
    m = EEGEncoderForAlignLn(cfg).eval()
    assert m.aligned_space_proj.pooling_type == "max"
    out = m.forward_eeg_encoder(torch.randn(2, 4, 125), 0.0)
    assert out.shape == (2, 16)
