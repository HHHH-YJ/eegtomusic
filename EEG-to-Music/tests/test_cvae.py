"""Direction 8: ConditionalVAE (music+subject conditioned) unit tests."""
import torch
from eegmusic.models.cvae import ConditionalVAE


def _model():
    return ConditionalVAE(eeg_shape=(125, 125), cond_dim=580, latent_dim=64, music_cond_dim=512)


def test_forward_shapes():
    m = _model()
    x = torch.randn(2, 1, 125, 125)
    c = torch.randn(2, 580)
    out = m(x, c)
    assert out["recon"].shape == (2, 1, 125, 125)
    assert out["mu"].shape == (2, 64)
    assert out["logvar"].shape == (2, 64)


def test_decode_shape():
    m = _model()
    z = torch.randn(2, 64)
    c = torch.randn(2, 580)
    assert m.decode(z, c).shape == (2, 1, 125, 125)


def test_music_cond_switch():
    m = _model()
    c = torch.randn(2, 580)
    cz = m.zero_music_cond(c)
    assert cz.shape == c.shape
    assert torch.all(cz[:, :512] == 0)             # music part zeroed
    assert torch.equal(cz[:, 512:], c[:, 512:])    # subject part kept


def test_loss_returns_three_terms():
    m = _model()
    x = torch.randn(2, 1, 125, 125)
    c = torch.randn(2, 580)
    out = m(x, c)
    total, recon_mse, kl = m.loss_fn(x, out["recon"], out["mu"], out["logvar"], beta=0.5)
    assert total.requires_grad
    assert recon_mse.ndim == 0 and kl.ndim == 0
    assert torch.allclose(total, recon_mse + 0.5 * kl)


def test_loss_scale_is_sum_not_mean():
    """Recon must be sum-scale (~15625x mean scale) to avoid posterior collapse."""
    m = _model()
    x = torch.zeros(1, 1, 4, 4)
    recon = torch.full((1, 1, 4, 4), 1.0)
    mu = torch.zeros(1, 64)
    logvar = torch.zeros(1, 64)
    _, recon_mse, _ = m.loss_fn(x, recon, mu, logvar)
    assert recon_mse.item() == 16.0        # 4*4*1.0, not 1.0


def test_encoder_dims_adapt_to_shape():
    m = ConditionalVAE(eeg_shape=(125, 125), cond_dim=580, latent_dim=256)
    x = torch.randn(1, 1, 125, 125)
    c = torch.randn(1, 580)
    out = m(x, c)
    assert out["mu"].shape == (1, 256)
