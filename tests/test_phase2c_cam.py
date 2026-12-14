from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import torch

from scripts.resnet_phase2c import build, gradcam, load_cpu


def test_untrained_cpu_cam(tmp_path):
    # Pure round-trip test. No ImageNet download or model training.
    net = build(pretrained=False)
    assert [k for k, v in net.named_parameters() if v.requires_grad] == ["fc.weight", "fc.bias"]
    path = tmp_path / "fixture.pt"
    torch.save(net.state_dict(), path)
    buf = BytesIO()
    Image.new("L", (60, 45), color=100).save(buf, format="PNG")
    score, heat = gradcam(load_cpu(path), buf.getvalue())
    assert 0 <= score <= 1
    assert heat.shape == (224, 224) and torch.isfinite(heat).all()
    assert 0 <= heat.min() <= heat.max() <= 1


def test_notebook_syntax():
    path = Path(__file__).resolve().parents[1] / "notebooks/phase2c_resnet18.ipynb"
    for cell in json.loads(path.read_text(encoding="utf8"))["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), str(path), "exec")
