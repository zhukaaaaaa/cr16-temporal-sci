"""CPU smoke test using synthetic tensors only."""
import torch
from model import CR16TemporalNullspaceMVP

torch.manual_seed(42)
torch.set_num_threads(2)
net = CR16TemporalNullspaceMVP()
video = torch.rand(2, 16, 12, 12)
mask = torch.rand(16, 12, 12)
y = net.measure(video, mask)
optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
initial = net.forward_components(y, mask)
torch.testing.assert_close(initial["output"], initial["x0"])
loss = (initial["output"] - video).square().mean()
loss.backward()
optimizer.step()
with torch.no_grad():
    out = net(y, mask)
    assert out.shape == video.shape
    assert (out - initial["x0"]).abs().max() > 1e-6
    error = (net.measure(out, mask) - y).abs().max().item()
    assert error < 2e-5, error
    print(f"PASS: nonzero correction after one update. Max measurement error: {error:.3g}")
