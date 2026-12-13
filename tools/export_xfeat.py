# Builds models/xfeat-detect.onnx: XFeat's keypoint heatmap times its reliability map, at input
# resolution, for js/xfeat.js. Run inside a clone of github.com/verlab/accelerated_features
# (Apache-2.0) with torch 1.13, onnx and onnxruntime: PYTHONPATH=. python export_xfeat.py
# InstanceNorm and unfold are replaced by equivalents the ONNX exporter handles at any input size.
import torch, torch.nn.functional as F, numpy as np
from modules.model import XFeatModel
net = XFeatModel(); net.load_state_dict(torch.load('weights/xfeat.pt', map_location='cpu')); net.eval()
class N(torch.nn.Module):
    def forward(s, x):
        m = x.mean(dim=(2, 3), keepdim=True); v = ((x - m) ** 2).mean(dim=(2, 3), keepdim=True)
        return (x - m) / torch.sqrt(v + 1e-5)
ref = lambda x: net(x)
x0 = torch.rand(1,1,64,64); a = net(x0)[1]; net.norm = N(); net._unfold2d = lambda x, ws=2: F.pixel_unshuffle(x, ws); print('norm diff', float((net(x0)[1]-a).abs().max()))
torch.set_grad_enabled(False)
for p in net.parameters(): p.requires_grad_(False)
class W(torch.nn.Module):
    def forward(s, x):
        _, K, H = net(x)
        sc = F.softmax(K, 1)[:, :64]
        B, _, h, w = sc.shape
        hm = sc.permute(0, 2, 3, 1).reshape(B, h, w, 8, 8).permute(0, 1, 3, 2, 4).reshape(B, 1, h * 8, w * 8)
        rel = F.interpolate(H, scale_factor=8.0, mode='bilinear', align_corners=False)
        return hm * rel
m = W(); x = torch.rand(1, 1, 576, 576)
torch.onnx.export(m, x, '../xfeat-detect.onnx', input_names=['image'], output_names=['score'], opset_version=17,
                  dynamic_axes={'image': {2: 'h', 3: 'w'}, 'score': {2: 'h', 3: 'w'}})
import onnxruntime as ort, time
s = ort.InferenceSession('../xfeat-detect.onnx')
for hw in [(576, 576), (320, 448)]:
    x = torch.rand(1, 1, *hw); t = time.time(); o = s.run(None, {'image': x.numpy()})[0]; dt = time.time() - t
    print(hw, o.shape, float(np.abs(o - m(x).detach().numpy()).max()), round(dt * 1000), 'ms')
