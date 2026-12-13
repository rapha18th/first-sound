"""Decode the DCASE parquet shards and cache Injini log-mels (float16) plus a few raw WAVs for front-end parity.

Usage: python tools/cache_mels.py
Writes data/mels/{split}.npz with arrays mel (N,128,1001) f16, machine, label, domain, file_id.
"""
import io
import os
import sys

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "injini"))
import features as F  # noqa: E402

F.MEL_MATRIX_PATH = os.path.join(ROOT, "models", "mel_kaldi_128x513.npy")
OUT = os.path.join(ROOT, "data", "mels")
WAVS = os.path.join(ROOT, "data", "wavs")
os.makedirs(OUT, exist_ok=True)
os.makedirs(WAVS, exist_ok=True)


def run(shards, name):
    mels, meta = [], []
    for batch in (b for sh in shards for b in pq.ParquetFile(sh).iter_batches(batch_size=50)):
        for r in batch.to_pylist():
            y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=False)
            if y.ndim > 1:
                y = y.mean(axis=1)
            if len(meta) < 12 and name == "test":
                sf.write(os.path.join(WAVS, f"{len(meta):02d}_{r['machine_type']}_{r['label']}.wav"), y, sr)
            y = F.resample_linear(y, sr, F.SR)
            mels.append(F.logmel(y, fixed=True).astype(np.float16))
            meta.append((r["machine_type"], r["label"], r["domain"], r["file_id"]))
        print(name, len(meta), flush=True)
    m = np.array(meta, dtype=object)
    np.savez(os.path.join(OUT, f"{name}.npz"), mel=np.stack(mels), machine=m[:, 0].astype(int),
             label=m[:, 1].astype(int), domain=m[:, 2].astype(int), file_id=m[:, 3].astype(str))


if __name__ == "__main__":
    d = os.path.join(ROOT, "data", "dcase", "data")
    import glob
    if "--train-only" not in sys.argv:
        run([os.path.join(d, "test-00000-of-00001.parquet")], "test")
    run(sorted(glob.glob(os.path.join(d, "train-*.parquet"))), "train")
