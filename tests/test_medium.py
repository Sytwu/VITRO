import pytest
import torch
import torch.nn.functional as F

from vitro.medium import Medium, sh_encoding


def test_zero_init_is_direction_independent():
    color, sigma_attn, sigma_bs = Medium()(F.normalize(torch.randn(5, 3), dim=-1))
    assert torch.allclose(color, torch.full((5, 3), 0.5))
    assert torch.allclose(sigma_attn, torch.full((5, 3), 0.6931472))  # softplus(0)
    assert torch.allclose(sigma_bs, sigma_attn)


def test_state_dict_names():
    shapes = {k: tuple(v.shape) for k, v in Medium().state_dict().items()}
    assert shapes == {
        "net.0.weight": (128, 16), "net.0.bias": (128,),
        "net.2.weight": (128, 128), "net.2.bias": (128,),
        "net.4.weight": (9, 128), "net.4.bias": (9,),
    }  # fmt: skip


def test_sh_encoding_is_orthonormal():
    generator = torch.Generator().manual_seed(0)
    d = F.normalize(torch.randn(200_000, 3, dtype=torch.float64, generator=generator), dim=-1)
    sh = sh_encoding(d, 3)
    gram = 4 * torch.pi * sh.T @ sh / len(d)  # Monte Carlo integral over the sphere
    assert torch.allclose(gram, torch.eye(16, dtype=torch.float64), atol=0.03)


@pytest.mark.gpu
def test_medium_in_the_tracer(blobs, camera_batch):
    from vitro.tracer import trace

    gaussians, batch = blobs(), camera_batch()
    B, H, W = batch.rays_ori.shape[:3]
    t_max = torch.full((B, H, W), 2.0, device="cuda")
    depth = torch.full((B, H, W), 0.5, device="cuda")
    color = torch.tensor([0.2, 0.5, 0.9], device="cuda").expand(B, H, W, 3).contiguous()
    sigma_bs = torch.tensor([0.1, 0.4, 1.3], device="cuda").expand(B, H, W, 3).contiguous()
    sigma_attn = torch.full((B, H, W, 3), 0.7, device="cuda")
    zero = torch.zeros_like(sigma_bs)

    # a medium of zero density changes nothing
    plain = trace(gaussians, batch, t_max)["pred_features"]
    clear = trace(gaussians, batch, t_max, [color, zero, zero, depth])["pred_features"]
    assert torch.allclose(plain, clear)

    # without Gaussians: colour * (B(depth) - B(depth + t_max)), B(s) = exp(-sigma_bs s), whatever sigma_attn
    hidden = torch.zeros(gaussians.num_gaussians, dtype=torch.bool, device="cuda")
    out = trace(gaussians, batch, t_max, [color, sigma_attn, sigma_bs, depth], visible=hidden)
    expected = color * (torch.exp(-sigma_bs * 0.5) - torch.exp(-sigma_bs * 2.5))
    assert torch.allclose(out["pred_features"], expected, atol=1e-5)

    # a Gaussian's colour is attenuated by A(s) = exp(-sigma_attn s): with sigma_bs = 0 only that is left
    dimmed = trace(gaussians, batch, t_max, [color, sigma_attn, zero, depth])["pred_features"]
    assert (dimmed <= plain + 1e-6).all() and dimmed.sum() < 0.9 * plain.sum()


# The backward kernel's medium gradients are approximate: sigma_attn is off by up to 25% and sigma_bs by up to 8%
# here. They are kept as they are, since the paper's runs trained with them.
SIGMA_ATTN_XFAIL = pytest.mark.xfail(strict=True, reason="approximate sigma_attn gradient of the backward kernel")


@pytest.mark.gpu
@pytest.mark.parametrize(
    "part, tolerance", [("colour", 0.02), pytest.param("sigma_attn", 0.02, marks=SIGMA_ATTN_XFAIL), ("sigma_bs", 0.1)]
)
def test_medium_gradients_match_finite_differences(part, tolerance, blobs, camera_batch):
    from vitro.tracer import trace

    gaussians, batch = blobs(n=16, density=-1.0), camera_batch()  # see-through: no early ray termination
    B, H, W = batch.rays_ori.shape[:3]
    t_max = torch.full((B, H, W), 3.0, device="cuda")
    depth = torch.full((B, H, W), 0.2, device="cuda")
    raw = torch.tensor([0.3, 0.6, 0.8, 0.4, 0.5, 0.6, 0.2, 0.3, 0.9], device="cuda", requires_grad=True)
    weights = torch.rand(B, H, W, 3, device="cuda", generator=torch.Generator("cuda").manual_seed(0))

    def loss(values):
        medium = [v.expand(B, H, W, 3).contiguous() for v in values.split(3)] + [depth]
        return (trace(gaussians, batch, t_max, medium)["pred_features"] * weights).sum()

    loss(raw).backward()
    first = 3 * ["colour", "sigma_attn", "sigma_bs"].index(part)
    for i in range(first, first + 3):
        step = torch.zeros(9, device="cuda")
        step[i] = 1e-2
        with torch.no_grad():
            numeric = (loss(raw + step) - loss(raw - step)) / 2e-2
        assert raw.grad[i].item() == pytest.approx(numeric.item(), rel=tolerance, abs=1e-2)
