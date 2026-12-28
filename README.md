# Darkroom

Darkroom indexes a local photo folder into one portable SQLite file. Search works offline with the index and a local CLIP text model.

## Status

The Go CLI scans files, queues image embeddings, runs a worker and searches by cosine distance. Lower distances indicate closer matches. Search uses image content alone. It has no OCR, filters or reranking. There is no phone client yet.

Build with Go 1.26 or newer. Use a Python environment with the dependencies in `requirements.txt` and its `python3` on PATH.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
CGO_ENABLED=0 go build -o darkroom ./cmd/darkroom
./darkroom scan --root ~/Pictures
./darkroom work
```

Run `./darkroom status` in another terminal. The worker keeps polling until interrupted. Press Ctrl-C once to finish the current attempt and stop. Unreadable images retry with backoff and appear under Dead after five failed attempts.

```sh
./darkroom search "the receipt from the dentist" --limit 3
./darkroom search "a red flower" --limit 5 --json
```

Use `--db` to change the default `./darkroom.db`. Both `work` and `search` accept `--models` (default `./artifacts`). Supply `image_tower_int8.onnx` for indexing and `text_tower_int8_mixed.onnx` for search. To export them, see [REPORT.md](REPORT.md). The binary includes the Python entry point and `artifacts/preprocess.json`. Each search starts a new text model process.

Rescan to detect additions, changes and deletions. An edit that preserves both file size and modification time remains invisible.

## Index file

Close all processes using the index before copying it so SQLite can checkpoint the WAL. Opening a v1 index upgrades it in place and queues embeddings for previously completed files.

| Table | Contents |
| --- | --- |
| files | Absolute path, size, modification time and SHA-256 |
| jobs | Queue, leases, attempts and error history |
| vectors | sqlite-vec vec0 with one 512-element int8 CLIP vector per embedded file, keyed by file ID |
| meta | Model, dimension, element type and SHA-256 of the preprocessing configuration |
| schema_version | Current schema version (2) |

## Measured

A CPU run over all 1,020 Oxford Flowers test images took 78.27 s wall time. Scanning took 6.43 s and the worker took 71.84 s including startup (70.43 ms/image). All 1,020 images embedded with zero failures or dead letters. The closed database occupied 1,085,440 bytes.

Using the ten prompts from [REPORT.md](REPORT.md) against the full split, eight first results matched the requested class. Prince of Wales feathers ranked second behind ball moss. Watercress was absent from the top three.

## Tests

Run `go test ./...` without models. Use `DARKROOM_MODELS="$PWD/artifacts" go test -count=1 ./...` to include real image inference.
