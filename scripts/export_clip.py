#!/usr/bin/env python
"""Export CLIP ViT-B/32 (laion2b_s34b_b79k) image + text towers to ONNX, fp32 and dynamic int8.

Outputs (in ./artifacts):
  image_tower_fp32.onnx        NCHW float32 224x224 -> 512-dim, L2-normalised in-graph
  text_tower_fp32.onnx         int64 input_ids + attention_mask -> 512-dim, L2-normalised in-graph
  image_tower_int8.onnx        dynamic int8 of the above (the scheme under test)
  text_tower_int8.onnx         dynamic int8 of the above (the scheme under test)
  text_tower_int8_mixed.onnx   dynamic int8, 12 MLP output projections kept fp32 (fallback, see REPORT.md)
  preprocess.json              weights identifier + preprocessing/tokenizer config
"""

import json
import pathlib

import onnx
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"
HF_REPO = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
HF_FILE = "open_clip_model.safetensors"
HF_SHA256 = "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6"

ROOT = pathlib.Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

CTX = 77
EMBED_DIM = 512
ONNX_OPSET = 17


class ImageTower(nn.Module):
    def __init__(self, visual):
        super().__init__()
        self.visual = visual

    def forward(self, pixel_values):
        return F.normalize(self.visual(pixel_values), dim=-1)


class TextTower(nn.Module):
    """Reimplementation of open_clip CLIP.encode_text, taking token ids + attention mask.

    open_clip's CLIP.encode_text hardcodes the causal mask and derives the EOS position
    from token ids. Here the same causal mask is combined with a padding mask derived
    from attention_mask, and pooling is done at the last attended position. For the
    left-aligned prefix masks the CLIP tokenizer produces this is bit-identical.
    """

    def __init__(self, clip):
        super().__init__()
        self.clip = clip

    def forward(self, input_ids, attention_mask):
        c = self.clip
        x = c.token_embedding(input_ids) + c.positional_embedding

        neg = torch.full((), float("-inf"), dtype=x.dtype)
        zero = torch.zeros((), dtype=x.dtype)

        keep = attention_mask.bool()                                    # [B, L]
        # Padding keys are masked out for every query. Position 0 is always a real token,
        # so even a pad row retains one unmasked key and cannot produce NaN.
        pad = torch.where(keep[:, None, None, :], zero, neg)            # [B, 1, L, L]
        mask = pad + c.attn_mask                                        # [B, 1, L, L] + causal

        x = c.transformer(x, attn_mask=mask)
        x = c.ln_final(x)

        idx = attention_mask.long().sum(dim=1) - 1                      # position of EOS
        pooled = x[torch.arange(x.shape[0]), idx] @ c.text_projection
        return F.normalize(pooled, dim=-1)


def export(module, args, path, input_names, output_names):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        module,
        args,
        str(path),
        input_names=input_names,
        output_names=output_names,
        opset_version=ONNX_OPSET,
        do_constant_folding=True,
        dynamo=False,
        dynamic_axes={n: {0: "batch"} for n in list(input_names) + list(output_names)},
    )
    onnx.checker.check_model(str(path))
    # torch's legacy exporter leaves a symbolic name on the embedding dimension of the
    # fp32 outputs (it is statically 512); pin it so consumers see a fixed shape.
    graph = onnx.load(str(path))
    for out in graph.graph.output:
        dims = out.type.tensor_type.shape.dim
        for i, d in enumerate(dims):
            if i > 0 and d.dim_param:
                d.ClearField("dim_param")
                d.dim_value = EMBED_DIM
    onnx.save(graph, str(path))
    return path.stat().st_size


def main():
    torch.manual_seed(0)
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, device="cpu"
    )
    model.eval()

    image_tower = ImageTower(model.visual).eval()
    text_tower = TextTower(model).eval()

    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    sample_text = ["a photo of a sunflower", "a photo of a rose"]
    sample_ids = tokenizer(sample_text)
    sample_mask = (sample_ids != 0).long()
    sample_px = torch.randn(2, 3, 224, 224)

    # --- reference check before export: wrappers must match open_clip exactly -----------
    with torch.no_grad():
        ref_img = F.normalize(model.encode_image(sample_px), dim=-1)
        ref_txt = F.normalize(model.encode_text(sample_ids), dim=-1)
        out_img = image_tower(sample_px)
        out_txt = text_tower(sample_ids, sample_mask)
    d_img = (out_img - ref_img).abs().max().item()
    d_txt = (out_txt - ref_txt).abs().max().item()
    print(f"wrapper vs open_clip: image {d_img:.2e}  text {d_txt:.2e}")
    assert d_img < 1e-5 and d_txt < 1e-5, "wrapper does not reproduce open_clip"

    files = {}
    files["image_fp32"] = export(
        image_tower, (sample_px,), ART / "image_tower_fp32.onnx",
        ["pixel_values"], ["image_embedding"],
    )
    files["text_fp32"] = export(
        text_tower, (sample_ids, sample_mask), ART / "text_tower_fp32.onnx",
        ["input_ids", "attention_mask"], ["text_embedding"],
    )

    # --- dynamic int8 quantisation -----------------------------------------------------
    quant_args = dict(weight_type=QuantType.QInt8, per_channel=False, reduce_range=False)

    quantize_dynamic(
        str(ART / "image_tower_fp32.onnx"), str(ART / "image_tower_int8.onnx"), **quant_args
    )
    quantize_dynamic(
        str(ART / "text_tower_fp32.onnx"), str(ART / "text_tower_int8.onnx"), **quant_args
    )

    # Fallback referenced in REPORT.md: the text tower's MLP output projections (c_proj)
    # see activation outliers (~200) that per-tensor dynamic int8 cannot represent.
    # Keeping just those 12 MatMuls in fp32 restores retrieval; everything else stays int8.
    fp32_graph = onnx.load(str(ART / "text_tower_fp32.onnx"))
    c_proj = [
        n.name for n in fp32_graph.graph.node
        if n.op_type == "MatMul" and "mlp/c_proj" in n.name
    ]
    assert len(c_proj) == 12, c_proj
    quantize_dynamic(
        str(ART / "text_tower_fp32.onnx"), str(ART / "text_tower_int8_mixed.onnx"),
        nodes_to_exclude=c_proj, **quant_args,
    )

    files["image_int8"] = (ART / "image_tower_int8.onnx").stat().st_size
    files["text_int8"] = (ART / "text_tower_int8.onnx").stat().st_size
    files["text_int8_mixed"] = (ART / "text_tower_int8_mixed.onnx").stat().st_size

    # --- preprocessing / weights metadata ---------------------------------------------
    cfg = open_clip.get_pretrained_cfg(MODEL_NAME, PRETRAINED)
    resize = preprocess.transforms[0]
    crop = preprocess.transforms[1]
    normalise = preprocess.transforms[-1]

    meta = {
        "weights": {
            "open_clip_model": MODEL_NAME,
            "pretrained_tag": PRETRAINED,
            "hf_repo": HF_REPO,
            "hf_file": HF_FILE,
            "hf_sha256": HF_SHA256,
            "open_clip_version": open_clip.__version__,
            "embed_dim": EMBED_DIM,
        },
        "preprocess": {
            "input": "RGB",
            "resize": {
                "size": int(resize.size),
                "mode": "shorter_side_to_size",
                "interpolation": "bicubic",
                "antialias": True,
            },
            "crop": {"size": [int(crop.size[0]), int(crop.size[1])], "mode": "center"},
            "to_tensor": {"scale": "uint8 / 255 -> [0, 1]", "layout": "NCHW", "dtype": "float32"},
            "mean": [float(v) for v in normalise.mean],
            "std": [float(v) for v in normalise.std],
            "onnx_input": {"name": "pixel_values", "shape": ["batch", 3, 224, 224]},
        },
        "text": {
            "tokenizer": "open_clip SimpleTokenizer (CLIP BPE)",
            "vocab_file": "bpe_simple_vocab_16e6 (bundled with open_clip)",
            "context_length": CTX,
            "pad_id": 0,
            "sot_id": 49406,
            "eot_id": 49407,
            "padding": "right pad with 0",
            "onnx_inputs": {
                "input_ids": {"dtype": "int64", "shape": ["batch", CTX]},
                "attention_mask": {"dtype": "int64", "shape": ["batch", CTX], "note": "1 = token, 0 = pad"},
            },
        },
        "outputs": {
            "image_embedding": {"dtype": "float32", "shape": ["batch", EMBED_DIM], "normalised": "l2"},
            "text_embedding": {"dtype": "float32", "shape": ["batch", EMBED_DIM], "normalised": "l2"},
            "similarity": "dot product == cosine similarity",
        },
        "quantisation": {
            "api": "onnxruntime.quantization.quantize_dynamic",
            "weight_type": "QInt8",
            "per_channel": False,
            "reduce_range": False,
            "activations": "dynamic, per-tensor",
            "onnx_opset": ONNX_OPSET,
            "onnxruntime": __import__("onnxruntime").__version__,
            "text_tower_int8_mixed_excluded_nodes": c_proj,
        },
        "artifacts_bytes": files,
    }
    (ART / "preprocess.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
