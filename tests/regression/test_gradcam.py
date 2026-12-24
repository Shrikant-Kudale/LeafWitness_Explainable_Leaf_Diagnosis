"""Regression: the closed-form Grad-CAM once clipped hardswish' to 0..1 and was up to 33% wrong."""
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
from configs.settings import ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "pipelines/04_train"))


@pytest.mark.parametrize("scale", [1.0, 4.0])
def test_closed_form_cam_equals_autograd(scale):
    from model import LeafNet
    torch.manual_seed(1)
    net = LeafNet(5).eval()
    with torch.no_grad():  # push head pre-activations across every hardswish region
        net.net.conv_head.weight *= scale
    x = torch.rand(1, 3, 224, 224)
    logits, cam = net(x)
    fmap = net.features(x).detach().requires_grad_(True)
    (grad,) = torch.autograd.grad(net.head(fmap)[1][0, logits.argmax()], fmap)
    want = torch.relu((grad.sum((2, 3), keepdim=True) * fmap).sum(1))
    assert torch.allclose(cam, want, rtol=1e-3, atol=1e-5 * float(want.max().clamp(min=1)))
