# CLIP ViT-B/32 int8 quantisation spike

Throwaway validation spike: can `CLIP ViT-B/32` survive dynamic int8 quantisation well
enough to be the retrieval backbone of a local photo search app?

**Short answer: the image tower survives, the text tower does not under plain dynamic int8.
The text-tower damage is a single activation outlier in block 0's MLP output projection
(`c_proj`); keeping that one MatMul in fp32 (or, redundantly, all twelve `c_proj` MatMuls)
recovers retrieval.**

## What was built

Sizes in MiB (bytes / 2^20), matching the on-disk files.

| artifact | scheme | size |
|---|---|---|
| `artifacts/image_tower_fp32.onnx` | fp32 | 335.3 MiB |
| `artifacts/image_tower_int8.onnx` | dynamic int8 (QInt8, per-tensor) | 84.6 MiB |
| `artifacts/text_tower_fp32.onnx` | fp32 | 242.1 MiB |
| `artifacts/text_tower_int8.onnx` | dynamic int8 (QInt8, per-tensor) | 61.2 MiB |
| `artifacts/text_tower_int8_mixed.onnx` | dynamic int8, 12 MLP `c_proj` MatMuls kept fp32 (diagnostic fallback, not the scheme under test) | 97.1 MiB |
| block-0-only text tower | dynamic int8, only block 0's MLP `c_proj` MatMul kept fp32 (measured here, not emitted by `export_clip.py`) | 64.2 MiB |

Supporting files: `artifacts/eval_results.json` (raw numbers), `artifacts/preprocess.json`
(weights id, resize/crop/mean/std, tokenizer and quantisation config), `data/flowers_test.parquet`
(the 41.2 MiB public eval set) and `data/flowers102_names.json` (cached class names).

* Model: `ViT-B-32`, pretrained tag `laion2b_s34b_b79k`, weights from
  `laion/CLIP-ViT-B-32-laion2B-s34B-b79K`, file `open_clip_model.safetensors`
  (sha256 `ac4f8c4b…56e6`), loaded through `open_clip_torch==4.3.0`.
* Image tower: `pixel_values` float32 `[batch, 3, 224, 224]` → `image_embedding` `[batch, 512]`,
  L2-normalised by a `ReduceL2`/`Div` inside the graph.
* Text tower: `input_ids` int64 `[batch, 77]` + `attention_mask` int64 `[batch, 77]` →
  `text_embedding` `[batch, 512]`, L2-normalised in-graph. Pooling is at the last attended
  token, which is the EOT position for the tokenizer's right-padded sequences.
* The export wrappers reproduce `open_clip`'s `encode_image`/`encode_text` bit-for-bit, and
  the exported fp32 ONNX reproduces torch to `2.44e-6` (image) / `4.17e-7` (text).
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
embedding: cosine falls to **0.43–0.78** across the ten eval queries (0.433 for
`"a photo of a toad lily"` up to 0.777 for `"a photo of a pink primrose"`). On a separate
probe outside those ten, `"a photo of a sunflower"`, it holds at 0.90.

**Changed conclusion:** the earlier version of this report put the failure on the twelve
MLP output projections collectively and quoted a 0.43–0.62 cosine spread. The spread is
actually 0.43–0.78, and the failure is not spread across the twelve layers — it is block 0
alone. Excluding groups of nodes and re-measuring embedding cosine shows this directly:

| excluded from int8 (kept fp32) | # MatMuls | text cosine vs fp32 |
|---|---|---|
| **block 0 `mlp/c_proj` only** | **1** | **0.974** |
| all twelve `mlp/c_proj` | 12 | 0.975 |
| block 0, all MatMuls | 8 | 0.987 |
| block 0 `c_proj` + `c_fc` | 2 | 0.982 |
| attention QKV (all blocks) | 60 | 0.638 |
| attention `out_proj` (all blocks) | 12 | 0.629 |
| `c_fc` (all blocks) | 12 | 0.636 |
| token embedding | — | 0.624 |
| final projection (`/MatMul`) | 1 | 0.626 |
| blocks 1–11, all MatMuls | 88 | 0.629 |

Excluding any single `c_proj` from blocks 1–11 changes cosine by less than 0.003 (0.626–0.629);
excluding block 0's `c_proj` alone restores it to 0.974. The twelve-layer exclusion only
looked effective because it happens to include block 0.

Two figures from the earlier version do not reproduce. It said "excluding anything else …
leaves it at 0.72–0.73"; the fresh exclusions of any non-`c_proj` group (QKV, `out_proj`,
`c_fc`, token embedding, final projection, blocks 1–11) all land at **0.62–0.64**, barely
above the all-int8 0.627. It also claimed the twelve-layer fix reaches "~0.99 on a larger
probe set"; that probe set is not in the repo and the claim cannot be checked here, so it is
dropped rather than restated.

The reason is visible in the activation ranges feeding those MatMuls. Block 0's MLP output
(the `c_proj` input) carries a single outlier channel that reaches ~158 at the SOT token
(position 0); every other block's `c_proj` input stays at ~3–5, and the median per-channel
maximum across all 97 MatMuls in the graph is ~11. Per-tensor dynamic activation
quantisation has to pick one scale for the whole tensor, so that one outlier channel in
block 0 clips the rest. (The earlier "60–200" figure described the *global* maxima of the
`c_fc` inputs, not the per-channel ranges of the `c_proj` inputs; the outlier that actually
matters is the single ~158 channel in block 0.)

**Changed conclusion:** keeping block 0's `c_proj` in fp32 recovers retrieval at **64.2 MiB**,
not the 97.1 MiB of the twelve-layer mixed variant. Over the same 10 prompts, each ranking
50 images, the block-0-only text tower gives cosine **0.974**, top-1 **0.80**, top-5 **0.90**,
MRR **0.843**, at 67,270,297 bytes (64.2 MiB) versus 101,859,303 bytes (97.1 MiB) for the
shipped twelve-layer variant. Keeping the extra eleven layers changes nothing material:
the 0.843 → 0.863 MRR difference is 0.020, and it comes entirely from two queries moving
up one or two ranks (the rank-3 query moves to 2, the rank-10 query to 8 or 9). The minimal
fix is one MatMul and 3.0 MiB over the all-int8 text tower, not twelve MatMuls and 36 MiB.

Three other fixes were tried and rejected: per-channel weight quantisation makes it worse
(text cosine **0.337**, image cosine **0.652** — both figures corrected from 0.46 / 0.70),
QUInt8 weights instead of QInt8 change nothing material (text **0.640**, previously stated
as 0.66), and per-channel activation smoothing was reported at 0.46–0.75 cosine but is not
reproducible from the scripts in this repo.

## Verdict

Plain dynamic int8 does **not** hold as specified: quantising both towers takes top-1 from
0.80 to 0.30 (−62 %), top-5 from 0.90 to 0.80, MRR from 0.835 to 0.460 (−45 %), and the int8
pair returns the same top-1 image as fp32 only 20 % of the time — that is a retrieval app
that feels broken, not slightly fuzzy, and it is far outside anything acceptable. The damage
is entirely in the text tower: the image tower in int8 alone keeps top-1 at 0.80, top-5 at
0.90 and MRR at 0.839 while shrinking from 335.3 MiB to 84.6 MiB, so int8 image embeddings
are safe to ship. For text, the specific failure is one activation outlier in block 0's MLP
output projection. Keeping just that single MatMul in fp32 (everything else int8, 64.2 MiB
vs 61.2 MiB) recovers top-1 0.80 / top-5 0.90 / MRR 0.843; keeping all twelve `c_proj`
MatMuls (97.1 MiB vs 61.2 MiB) gives the same top-1 / top-5 and MRR 0.863, with the same
top-1 class on 9 of 10 queries and the same top-1 image on 6 of 10 — retrieval quality is
preserved even though the fine ordering of near-neighbours shifts slightly. So the backbone
survives int8 only in the asymmetric form — int8 image tower plus a mixed int8/fp32 text
tower — and anyone planning "quantise both towers and ship" should not. The caveat on these
numbers: 50 images and 10 queries give coarse resolution (top-1 and top-5 are means over the
10 queries, so a single query flipping is 10 percentage points) and all queries are
single-class captions, so the absolute values are only meaningful as a fp32-vs-int8 delta;
the delta is large enough that the conclusion does not depend on the sample size.

## Reproducing

```bash
python scripts/export_clip.py   # downloads weights, writes all ONNX + preprocess.json
python scripts/check_clip.py    # downloads the flowers test parquet, writes eval_results.json
```

Both run offline after the first pass. Weights: ~605 MB from HF. Dataset: 41.2 MiB parquet.
`requirements.txt` pins every package; torch/torchvision CPU wheels need
`--index-url https://download.pytorch.org/whl/cpu`.

The 64.2 MiB block-0-only variant is not emitted by `export_clip.py`; it is the same
`quantize_dynamic` call with `nodes_to_exclude` limited to
`/transformer/resblocks.0/mlp/c_proj/MatMul`. All other numbers above come from the two
scripts unchanged.
