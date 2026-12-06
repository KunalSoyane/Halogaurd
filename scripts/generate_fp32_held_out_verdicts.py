"""Generate and save stored FP32-ORT verdicts on held-out pairs with provenance metadata."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    cache_dir = Path("C:/Users/Kunal/AppData/Local/haloguard/haloguard/Cache/models/nli-deberta-v3-small")
    fp32_model = cache_dir / "model.onnx"
    tok_file = cache_dir / "tokenizer.json"
    held_out_file = Path("tests/golden_dataset/held_out_pairs.jsonl")
    out_file = Path("tests/golden_dataset/fp32_held_out_verdicts.json")

    tokenizer = Tokenizer.from_file(str(tok_file))
    sess = ort.InferenceSession(str(fp32_model), providers=["CPUExecutionProvider"])

    pairs = [
        json.loads(line)
        for line in held_out_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    verdicts = []

    for idx, p in enumerate(pairs):
        enc = tokenizer.encode(p["context"], p["response"])
        ids = np.array([enc.ids[:512]], dtype=np.int64)
        mask = np.array([enc.attention_mask[:512]], dtype=np.int64)
        logits = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0][0]
        m = max(float(x) for x in logits)
        exps = [math.exp(float(x) - m) for x in logits]
        ent = exps[1] / sum(exps)
        risk = 1.0 - ent
        v = "PASS" if risk < 0.70 else ("FLAG" if risk < 0.90 else "BLOCK")
        verdicts.append({
            "idx": idx,
            "verdict": v,
            "risk": round(risk, 6),
            "binary_pred": 0 if v == "PASS" else 1,
            "label": p["label"],
        })

    payload = {
        "ort_version": ort.__version__,
        "numpy_version": np.__version__,
        "script": "scripts/generate_fp32_held_out_verdicts.py",
        "dataset": held_out_file.as_posix(),
        "dataset_sha256": sha256_of(held_out_file),
        "model_sha256": sha256_of(fp32_model),
        "count": len(verdicts),
        "verdicts": verdicts,
    }
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(verdicts)} FP32 verdicts to {out_file} (ort={ort.__version__}, sha256={sha256_of(out_file)})")


if __name__ == "__main__":
    main()
