"""ONNX used only to get pretrained representations and pair logits."""
from hashlib import sha256
import json
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from lexical import ROOT

VECTORS = ROOT / "index" / "vectors.npy"


def verify():
    manifest = json.loads((ROOT / "models/manifest.json").read_text())
    for name, (_, expected) in manifest.items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {name}")


class Encoder:
    def __init__(self, kind):
        path = ROOT / "models" / kind
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tok.enable_truncation(max_length=128 if kind == "dense" else 256)
        self.tok.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(path / "model.onnx"), sess_options=options,
                                          providers=["CPUExecutionProvider"])
        self.kind = kind

    def batch(self, texts):
        rows = self.tok.encode_batch(texts)
        mask = np.array([r.attention_mask for r in rows], dtype=np.int64)
        inputs = dict(input_ids=np.array([r.ids for r in rows], dtype=np.int64),
                      token_type_ids=np.array([r.type_ids for r in rows], dtype=np.int64),
                      attention_mask=mask)
        output = self.model.run(None, inputs)[0]
        if self.kind == "rerank":
            return output.reshape(-1)
        weights = mask[:, :, None].astype(np.float32)
        pooled = (output * weights).sum(axis=1) / weights.sum(axis=1)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)

    def encode(self, texts):
        batches = []
        for start in range(0, len(texts), 16):
            batches.append(self.batch(texts[start:start + 16]))
            if len(texts) > 500 and start % 800 == 0:
                print("Encoded", start, "of", len(texts), flush=True)
        return np.concatenate(batches)


def passage(doc):
    return doc["title"] + " " + doc["abstract"]


def rebuild(docs, dense):
    vectors = dense.encode([passage(d) for d in docs])
    assert vectors.shape == (len(docs), 384) and np.isfinite(vectors).all()
    VECTORS.parent.mkdir(exist_ok=True)
    temp = VECTORS.with_suffix(".tmp.npy")
    np.save(temp, vectors)
    temp.replace(VECTORS)
    return vectors


if __name__ == "__main__":
    from lexical import corpus
    verify()
    rebuild(corpus(), Encoder("dense"))
