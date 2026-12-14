#!/usr/bin/env python
"""Verify the fp32 CLIP pair against the int8 ONNX pair on a small public retrieval set.

Dataset: Oxford Flowers 102 from the public HF mirror `nkirschi/oxford-flowers`, the
1,020-image split its card labels `test` (LFS sha256 pinned below). 50 images = 10 classes
x 5 images, classes spread evenly over the 102-class label space. 10 queries = one
"a photo of a <class>" caption per class. Each query ranks all 50 images by cosine.

Runs six combinations:
  fp32 torch pair                (reference)
  fp32 onnx pair                 (export sanity: must match torch)
  int8 both towers               (plain dynamic int8, the scheme under test)
  int8 image / fp32 text         (ablation)
  fp32 image / int8 text         (ablation)
  int8 image / mixed text        (dynamic int8 with 12 MLP output projections kept fp32)

Writes artifacts/eval_results.json.
"""

import io
import json
import pathlib
import re
import urllib.request

import numpy as np
import onnxruntime as ort
import open_clip
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
DATA = ROOT / "data"

PARQUET = DATA / "flowers_test.parquet"
PARQUET_URL = (
    "https://huggingface.co/datasets/nkirschi/oxford-flowers/resolve/main/"
    "data/test-00000-of-00001-96eeec628415add6.parquet"
)
PARQUET_SHA256 = "f7582775856bfbb59f4bffed920b0977ebd1722deea93d6200e840732b92e4a0"

# nkirschi parquet label -> original 1-based Oxford id (its README class names are ids)
MAPPING_URL = "https://huggingface.co/datasets/nkirschi/oxford-flowers/raw/main/README.md"
# original 1-based Oxford id -> human name
NAMES_URL = "https://huggingface.co/datasets/dpdl-benchmark/oxford_flowers102/raw/main/README.md"
NAMES_CACHE = DATA / "flowers102_names.json"

CLASSES = [0, 11, 22, 34, 45, 56, 67, 79, 90, 101]  # parquet labels, spread over 102
PER_CLASS = 5


def https(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode("utf-8")


def ensure_dataset() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    if not PARQUET.exists():
        print(f"downloading {PARQUET_URL}")
        with urllib.request.urlopen(PARQUET_URL, timeout=600) as r:
            PARQUET.write_bytes(r.read())
    import hashlib
    sha = hashlib.sha256(PARQUET.read_bytes()).hexdigest()
    print(f"{PARQUET} sha256={sha}")
    assert sha == PARQUET_SHA256, "unexpected dataset file"


def load_names() -> dict[int, str]:
    """Return {parquet label: flower name} for the 102 Oxford classes.

    Cached after the first run so evaluation is offline afterwards.
    """
    if NAMES_CACHE.exists():
        raw = json.loads(NAMES_CACHE.read_text())
        return {int(k): v for k, v in raw.items()}

    mapping_md = https(MAPPING_URL)
    names_md = https(NAMES_URL)
    # nkirschi README: class_label names are the original 1-based Oxford ids
    section = mapping_md.split("class_label:", 1)[1].split("splits:", 1)[0]
    pairs = {int(m.group(1)): int(m.group(2))
             for m in re.finditer(r"^          '(\d+)': '(\d+)'$", section, re.M)}
    assert len(pairs) == 102, len(pairs)

    # dpdl README: names keyed by 0-based original id
    names = {int(m.group(1)): m.group(2).strip()
             for m in re.finditer(r"^          '(\d+)': (.+)$",
                                  names_md.split("dataset_info:", 1)[1].split("splits:", 1)[0], re.M)}
    assert len(names) == 102, len(names)

    resolved = {label: names[orig - 1] for label, orig in pairs.items()}
    NAMES_CACHE.write_text(json.dumps({str(k): v for k, v in resolved.items()}, indent=2))
    return resolved


def load_images(by_label, classes):
    paths, labels, pixels = [], [], []
    for cls in classes:
        for idx, row in enumerate(by_label[cls][:PER_CLASS]):
            paths.append(f"class{cls:03d}_{idx}.jpg")
            labels.append(cls)
            pixels.append(Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB"))
    return paths, np.array(labels), pixels


def ranking_metrics(scores, labels, classes):
    """scores: [n_queries, n_images] cosine. Query i is relevant to class classes[i]."""
    order = np.argsort(-scores, axis=1)
    top1 = float(np.mean([labels[order[i, 0]] == classes[i] for i in range(len(classes))]))
    top5 = float(np.mean([classes[i] in labels[order[i, :5]] for i in range(len(classes))]))
    mrr = float(np.mean([
        1.0 / (1 + int(np.where(labels[order[i]] == classes[i])[0][0]))
        for i in range(len(classes))
    ]))
    return dict(top1=top1, top5=top5, mrr=mrr, order=order)


def onnx_embeddings(path, feed, input_names):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, {n: feed[n] for n in input_names})[0]


def main():
    ensure_dataset()
    names = load_names()

    table = pq.read_table(PARQUET)
    by_label: dict[int, list] = {}
    for row in table.to_pylist():
        by_label.setdefault(row["label"], []).append(row)
    for cls in CLASSES:
        assert len(by_label.get(cls, [])) >= PER_CLASS, cls

    paths, labels, pil = load_images(by_label, CLASSES)

    # names is keyed by parquet label
    queries = [f"a photo of a {names[c]}" for c in CLASSES]

    print(f"{len(paths)} images, {len(queries)} queries")
    for q in queries:
        print("  query:", q)

    # --- fp32 torch reference ----------------------------------------------------------
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", device="cpu"
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    pixel = torch.stack([preprocess(im) for im in pil])
    ids = tokenizer(queries)
    mask = (ids != 0).long()

    with torch.no_grad():
        I_torch = F.normalize(model.encode_image(pixel), dim=-1).numpy()
        T_torch = F.normalize(model.encode_text(ids), dim=-1).numpy()

    # --- onnx pairs --------------------------------------------------------------------
    feed = {"pixel_values": pixel.numpy(), "input_ids": ids.numpy(), "attention_mask": mask.numpy()}
    I_fp32 = onnx_embeddings(ART / "image_tower_fp32.onnx", feed, ["pixel_values"])
    T_fp32 = onnx_embeddings(ART / "text_tower_fp32.onnx", feed, ["input_ids", "attention_mask"])
    I_int8 = onnx_embeddings(ART / "image_tower_int8.onnx", feed, ["pixel_values"])
    T_int8 = onnx_embeddings(ART / "text_tower_int8.onnx", feed, ["input_ids", "attention_mask"])
    T_mixed = onnx_embeddings(ART / "text_tower_int8_mixed.onnx", feed,
                              ["input_ids", "attention_mask"])

    print(f"onnx fp32 vs torch: image max|d|={np.abs(I_fp32 - I_torch).max():.2e} "
          f"text max|d|={np.abs(T_fp32 - T_torch).max():.2e}")
    print(f"int8 vs fp32 embedding cosine: image mean={np.mean((I_int8 * I_torch).sum(1)):.4f} "
          f"text mean={np.mean((T_int8 * T_torch).sum(1)):.4f}")
    print(f"int8-mixed vs fp32 embedding cosine: text mean="
          f"{np.mean((T_mixed * T_torch).sum(1)):.4f}")

    combos = {
        "fp32_torch": (I_torch, T_torch),
        "fp32_onnx": (I_fp32, T_fp32),
        "int8_both": (I_int8, T_int8),
        "int8_image_only": (I_int8, T_fp32),
        "int8_text_only": (I_fp32, T_int8),
        "int8_image_plus_mixed_text": (I_int8, T_mixed),
    }
    results = {}
    for name, (I, T) in combos.items():
        m = ranking_metrics(T @ I.T, labels, CLASSES)
        results[name] = {k: v for k, v in m.items() if k != "order"}
        results[name]["per_query_rank"] = [
            int(np.where(labels[m["order"][i]] == CLASSES[i])[0][0]) + 1
            for i in range(len(CLASSES))
        ]

    ref = combos["fp32_torch"]
    for name, (I, T) in combos.items():
        score = T @ I.T
        ref_score = ref[1] @ ref[0].T
        # exact same top-1 image
        results[name]["top1_agreement_with_torch"] = float(np.mean(
            np.argmax(score, 1) == np.argmax(ref_score, 1)))
        # same top-1 class label (less strict; chance level 0.1)
        results[name]["top1_class_agreement_with_torch"] = float(np.mean(
            labels[np.argmax(score, 1)] == labels[np.argmax(ref_score, 1)]))

    header = f"{'pair':18s} {'top1':>6s} {'top5':>6s} {'mrr':>6s} {'top1-agree':>10s}"
    print(header)
    for name in combos:
        r = results[name]
        print(f"{name:18s} {r['top1']:6.2f} {r['top5']:6.2f} {r['mrr']:6.3f} "
              f"{r['top1_agreement_with_torch']:10.2f}")

    payload = {
        "dataset": {
            "name": "Oxford Flowers 102, test split",
            "source": PARQUET_URL,
            "sha256": PARQUET_SHA256,
            "images": len(paths),
            "classes": CLASSES,
            "per_class": PER_CLASS,
            "queries": queries,
        },
        "results": results,
        "embedding_cosine_vs_fp32": {
            "image_int8": float(np.mean((I_int8 * I_torch).sum(1))),
            "text_int8": float(np.mean((T_int8 * T_torch).sum(1))),
            "text_int8_mixed": float(np.mean((T_mixed * T_torch).sum(1))),
        },
        "onnx_fp32_max_abs_diff_vs_torch": {
            "image": float(np.abs(I_fp32 - I_torch).max()),
            "text": float(np.abs(T_fp32 - T_torch).max()),
        },
    }
    (ART / "eval_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {ART / 'eval_results.json'}")


if __name__ == "__main__":
    main()
