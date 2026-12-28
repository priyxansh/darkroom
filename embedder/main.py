import json
import signal
import sys
from functools import cache

import numpy as np
import onnxruntime as ort
from PIL import Image

# The parent gives an in-flight request time to finish on Ctrl-C.
signal.signal(signal.SIGINT, signal.SIG_IGN)
config = json.loads(sys.argv[1])
models = dict(zip(("embed_image", "embed_text"), sys.argv[2:4]))


@cache
def session(op):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(models[op], options, providers=["CPUExecutionProvider"])


@cache
def tokenizer():
    from open_clip import get_tokenizer

    return get_tokenizer(config["weights"]["open_clip_model"])


def pixels(path):
    p = config["preprocess"]
    with Image.open(path) as source:
        image = source.convert(p["input"])
    w, h = image.size
    short = p["resize"]["size"]
    # Pillow's bicubic resampling includes antialiasing on downscale.
    w, h = (side * short // min(w, h) for side in (w, h))
    image = image.resize((w, h), Image.Resampling.BICUBIC)
    height, width = p["crop"]["size"]
    x, y = round((w - width) / 2), round((h - height) / 2)
    image = image.crop((x, y, x + width, y + height))
    values = np.asarray(image, dtype=np.float32) / 255
    values -= np.asarray(p["mean"], dtype=np.float32)
    values /= np.asarray(p["std"], dtype=np.float32)
    return values.transpose(2, 0, 1)[None]


def embed(request):
    op = request["op"]
    tower = session(op)
    if op == "embed_image":
        inputs = {"pixel_values": pixels(request["path"])}
    else:
        ids = tokenizer()([request["text"]]).numpy().astype(np.int64)
        mask = (ids != config["text"]["pad_id"]).astype(np.int64)
        inputs = {"input_ids": ids, "attention_mask": mask}
    vector = tower.run(None, inputs)[0][0]
    return np.clip(np.rint(vector * 127), -127, 127).astype(np.int8).tolist()


def serve():
    try:
        session(sys.argv[4])
        if sys.argv[4] == "embed_text":
            tokenizer()
    except Exception as exc:
        print(json.dumps({"id": 0, "error": str(exc)}), flush=True)
        return
    print(json.dumps({"id": 0, "ready": True}), flush=True)
    for line in sys.stdin:
        request_id = None
        try:
            request = json.loads(line)
            request_id = request["id"]
            response = {"id": request_id, "vector": embed(request)}
        except Exception as exc:
            response = {"id": request_id, "error": str(exc)}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    serve()
