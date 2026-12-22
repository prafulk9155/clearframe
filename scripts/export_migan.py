"""How models/migan_512.onnx was made. Only needed to rebuild it (pip install torch onnx onnxscript).

Weights: MI-GAN-512 Places2, (c) 2024 Picsart AI Research, MIT.
  curl -LO https://github.com/Sanster/models/releases/download/migan/migan_traced.pt
  curl -LO https://raw.githubusercontent.com/Picsart-AI-Research/MI-GAN/main/lib/model_zoo/migan_inference.py
  python scripts/export_migan.py migan_traced.pt models/migan_512.onnx
"""
import collections
import io
import pickle
import sys
import zipfile

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, ".")
from migan_inference import Generator, Upsample2d  # noqa: E402

src, dst = sys.argv[1:3]
archive = zipfile.ZipFile(src)


class Module:
    def __setstate__(self, state):
        self.__dict__.update(state)


class WeightsOnly(pickle.Unpickler):
    """Reads tensors only; any other object in the file is refused."""

    def find_class(self, module, name):
        if module.startswith("__torch__"):
            return type(name, (Module,), {})
        if name == "_rebuild_tensor_v2":
            return lambda st, off, size, stride, *_: torch.as_strided(st, size, stride, off).clone()
        if name == "_rebuild_parameter":
            return lambda data, *_: data
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if module == "torch" and name.endswith("Storage"):
            return name
        raise pickle.UnpicklingError(f"refused {module}.{name}")

    def persistent_load(self, pid):
        _, kind, key, _, count = pid
        dtype = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64}[kind]
        return torch.from_numpy(np.frombuffer(archive.read(f"migan_traced/data/{key}"), dtype)[:count].copy())


def tensors(mod, prefix=""):
    for k, v in vars(mod).items():
        if isinstance(v, torch.Tensor):
            yield prefix + k, v
        elif isinstance(v, Module):
            yield from tensors(v, f"{prefix}{k}.")


state = dict(tensors(WeightsOnly(io.BytesIO(archive.read("migan_traced/data.pkl"))).load()))
net = Generator(512).eval()
res = net.load_state_dict(state, strict=False)
# same constant upsampling grid under two names; anything else missing is an error
assert all(k.endswith("filter_const") for k in res.missing_keys), res.missing_keys
assert all(k.endswith("insert_zeros.weight") for k in res.unexpected_keys), res.unexpected_keys

sample = torch.rand(1, 4, 512, 512) * 2 - 1
with torch.no_grad():
    expected = net(sample)


def upsample(self, x):
    """Insert zeros + pad + filter == one transposed convolution (the filter is symmetric).

    Same numbers without three full-size temporary buffers, which is what lets the
    model run on a 512 MB server."""
    return torch.nn.functional.conv_transpose2d(x, self.filter.weight, stride=2, padding=1,
                                                groups=x.shape[1])


Upsample2d.forward = upsample

STRIPS, HALO = 4, 16


def sep_conv(layer, x, noise_rows):
    """SeparableConv2d.forward for a horizontal strip (the fixed noise is sliced to match)."""
    x = layer.activation(layer.conv1(x))
    x = layer.conv2(x)
    if layer.upsample is not None:
        x = layer.upsample(x)
    return layer.activation(x + layer.noise_const[noise_rows] * layer.noise_strength)


def forward(self, inp):
    """Same network, but the 512px layers (64 channels, ~70 MB per buffer) run in strips.

    They only look a few pixels around, so with a small halo the result is identical."""
    enc, syn = self.encoder, self.synthesis
    step = 512 // STRIPS
    rows = [(i * step, max(0, i * step - HALO), min(512, (i + 1) * step + HALO)) for i in range(STRIPS)]

    first = []
    for y, lo, hi in rows:
        x, _ = enc.b512(None, inp[:, :, lo:hi])
        first.append(x[:, :, (y - lo) // 2:(y - lo + step) // 2])
    x, feats = torch.cat(first, 2), {}
    for res in enc.encode_res[1:-1]:
        x, feats[res] = getattr(enc, f"b{res}")(x, inp)
    x, feats[4] = enc.b4(x, inp)

    x, img = syn.b4(x, feats[4])
    for res in syn.block_res[1:-1]:
        x, img = getattr(syn, f"b{res}")(x, feats[res], img)

    last, out = syn.b512, []
    for y, lo, hi in rows:
        half = slice(lo // 2, hi // 2)
        e = enc.b512
        feat = e.conv1(e.activation(e.fromrgb(inp[:, :, lo:hi])))   # recomputed, not kept
        z = sep_conv(last.conv1, x[:, :, half], slice(lo, hi)) + feat
        z = sep_conv(last.conv2, z, slice(lo, hi))
        rgb = last.torgb(z) + last.upsample(img[:, :, half])
        out.append(rgb[:, :, y - lo:y - lo + step])
    return torch.cat(out, 2)


Generator.forward = forward
with torch.no_grad():
    drift = (net(sample) - expected).abs().max().item()
assert drift < 1e-3, drift

torch.onnx.export(net, (torch.zeros(1, 4, 512, 512),), dst, input_names=["input"],
                  output_names=["output"], opset_version=18, dynamo=True, external_data=False)

# Store weights as fp16 + Cast: half the file size; ONNX Runtime folds them back to fp32 on load.
model = onnx.load(dst)
graph, casts, weights = model.graph, [], []
for t in graph.initializer:
    if t.data_type == TensorProto.FLOAT and np.prod(t.dims) > 64:
        weights.append(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float16), t.name + "_fp16"))
        casts.append(helper.make_node("Cast", [t.name + "_fp16"], [t.name], to=TensorProto.FLOAT))
    else:
        weights.append(t)
nodes = casts + list(graph.node)
del graph.initializer[:], graph.node[:], graph.value_info[:]
graph.initializer.extend(weights)
graph.node.extend(nodes)
for n in graph.node:
    n.doc_string = ""
    del n.metadata_props[:]
model.producer_name = "MI-GAN 512 Places2, (c) 2024 Picsart AI Research, MIT"
onnx.checker.check_model(model)
onnx.save(model, dst)
