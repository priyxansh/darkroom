# CLIP ViT-B/32 int8 quantisation spike

Throwaway validation spike: can `CLIP ViT-B/32` survive dynamic int8 quantisation well
enough to be the retrieval backbone of a local photo search app?

**Short answer: the image tower survives, the text tower does not. Plain dynamic int8 on
both towers fails the test; the only version that holds is the image tower in int8 plus a
mixed text tower with the 12 MLP output projections left in fp32.**

## What was built

| artifact | scheme | size |
|---|---|---|
| `artifacts/image_tower_fp32.onnx` | fp32 | 336 MB |
| `artifacts/image_tower_int8.onnx` | dynamic int8 (QInt8, per-tensor) | 85 MB |
| `artifacts/text_tower_fp32.onnx` | fp32 | 243 MB |
| `artifacts/text_tower_int8.onnx` | dynamic int8 (QInt8, per-tensor) | 62 MB |
| `artifacts/text_tower_int8_mixed.onnx` | dynamic int8, 12 MLP `c_proj` MatMuls kept fp32 (diagnostic fallback, not the scheme under test) | 98 MB |

Supporting files: `artifacts/eval_results.json` (raw numbers), `artifacts/preprocess.json`
(weights id, resize/crop/mean/std, tokenizer and quantisation config), `data/flowers_test.parquet`
(the 42 MB public eval set) and `data/flowers102_names.json` (cached class names).

* Model: `ViT-B-32`, pretrained tag `laion2b_s34b_b79k`, weights from
  `laion/CLIP-ViT-B-32-laion2B-s34B-b79K`, file `open_clip_model.safetensors`
  (sha256 `ac4f8c4b…56e6`), loaded through `open_clip_torch==4.3.0`.
* Image tower: `pixel_values` float32 `[batch, 3, 224, 224]` → `image_embedding` `[batch, 512]`,
  L2-normalised by a `ReduceL2`/`Div` inside the graph.
* Text tower: `input_ids` int64 `[batch, 77]` + `attention_mask` int64 `[batch, 77]` →
  `text_embedding` `[batch, 512]`, L2-normalised in-graph. Pooling is at the last attended
  token, which is the EOT position for the tokenizer's right-padded sequences.
* The export wrappers reproduce `open_clip`'s `encode_image`/`encode_text` bit-for-bit, and
  the exported fp32 ONNX reproduces torch to `2.4e-6` (image) / `4.2e-7` (text).
* Quantisation is `onnxruntime.quantization.quantize_dynamic(..., weight_type=QuantType.QInt8,
  per_channel=False, reduce_range=False)`, i.e. dynamic activations, per-tensor symmetric
  int8 weights. No fp16, no QAT, no calibration data. Preprocessing config and the exact
  weights identifier are in `artifacts/preprocess.json`.

## Evaluation

50 images (10 classes × 5) from the public Oxford Flowers 102 test split
(`nkirschi/oxford-flowers`, sha256 `f7582775…e4a0`), 10 text queries of the form
`"a photo of a <class>"`, each query ranks all 50 images by cosine similarity.
Full numbers in `artifacts/eval_results.json`.

| pair | top-1 | top-5 | MRR | top-1 agreement with fp32 |
|---|---|---|---|---|
| fp32 torch (reference) | 0.80 | 0.90 | 0.835 | — |
| fp32 ONNX | 0.80 | 0.90 | 0.835 | 1.00 |
| **int8 both towers (the scheme under test)** | **0.30** | **0.80** | **0.460** | **0.20** |
| int8 image + fp32 text | 0.80 | 0.90 | 0.839 | 0.80 |
| fp32 image + int8 text | 0.50 | 0.80 | 0.619 | 0.10 |
| int8 image + mixed text | 0.80 | 0.90 | 0.863 | 0.60 |

Embedding cosine vs fp32: image tower int8 **0.960**, text tower int8 **0.627**,
mixed text tower **0.975**.

Per-query rank of the first correct image, fp32 → int8 both towers:
`1→1, 1→1, 1→36, 4→5, 1→4, 1→1, 1→2, 1→4, 10→4, 1→8`.

## Where the text tower breaks

The degradation is localised and reproducible. Quantising only the image tower costs
nothing measurable (top-1 0.80, MRR 0.839, same top-1 class every query). Quantising only
the text tower drops top-1 to 0.50 and MRR to 0.619, and it is not a global blunting of the
embedding: cosine stays at 0.90 for `"a photo of a sunflower"` but falls to 0.43–0.62 for
less common class names.

Excluding groups of nodes and re-measuring embedding cosine pins it down: excluding the
12 `mlp/c_proj` MatMuls restores cosine to 0.975 on the eval queries (~0.99 on a larger
probe set); excluding anything else (attention QKV, `out_proj`, `c_fc`, token embedding,
the final projection, whole blocks) leaves it at 0.72–0.73. The reason is visible in the
activation ranges feeding those MatMuls: the MLP output activations have per-channel maxima
around 60–200 while the median across the graph is ~13, so per-tensor dynamic activation
quantisation clips them. Three other fixes were tried and rejected: per-channel weight
quantisation makes it worse (image cosine 0.70, text 0.46), QUInt8 weights instead of QInt8
change nothing material (text 0.66), and per-channel activation smoothing — dividing the
MatMul input by captured channel scales folded into the weights — still gives 0.46–0.75
cosine. The simple honest fix that works is keeping those 12 layers fp32, which costs 36 MB
over the all-int8 text tower.

## Verdict

Plain dynamic int8 does **not** hold as specified: quantising both towers takes top-1 from
0.80 to 0.30 (−62 %), top-5 from 0.90 to 0.80, MRR from 0.835 to 0.460 (−45 %), and the int8
pair returns the same top-1 image as fp32 only 20 % of the time — that is a retrieval app
that feels broken, not slightly fuzzy, and it is far outside anything acceptable. The damage
is entirely in the text tower: the image tower in int8 alone keeps top-1 at 0.80, top-5 at
0.90 and MRR at 0.839 while shrinking from 336 MB to 85 MB, so int8 image embeddings are
safe to ship. For text, the specific failure is the MLP output projections' activation
outliers, and keeping just those 12 MatMuls in fp32 (everything else int8, 98 MB vs 62 MB)
recovers top-1 0.80 / top-5 0.90 / MRR 0.863, with the same top-1 class on 9 of 10 queries
and the same top-1 image on 6 of 10 — retrieval quality is preserved even though the fine
ordering of near-neighbours shifts slightly. So the backbone survives int8 only in the
asymmetric form — int8 image tower plus mixed int8/fp32 text tower — and anyone planning
"quantise both towers and ship" should not. The caveat on these numbers: 50 images and
10 queries give coarse resolution (one image is 2 percentage points of top-1) and all
queries are single-class captions, so the absolute values are only meaningful as a
fp32-vs-int8 delta; the delta is large enough that the conclusion does not depend on the
sample size.

## Reproducing

```bash
python scripts/export_clip.py   # downloads weights, writes all ONNX + preprocess.json
python scripts/check_clip.py    # downloads the flowers test parquet, writes eval_results.json
```

Both run offline after the first pass. Weights: ~605 MB from HF. Dataset: 42 MB parquet.
`requirements.txt` pins every package; torch/torchvision CPU wheels need
`--index-url https://download.pytorch.org/whl/cpu`.
