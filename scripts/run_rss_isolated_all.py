"""Isolated per-model subprocess RSS measurements using Windows peak_wset (psutil).

Tests short input, 22-window long context, and ~59-window long context,
both with MAX_CHUNK_BATCH=8 and without batch cap (full batch).
"""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _report_header import print_report_header

CACHE_DIR = Path("C:/Users/Kunal/AppData/Local/haloguard/haloguard/Cache/models/nli-deberta-v3-small")
MODELS: dict[str, Path] = {
    "FP32-ORT": CACHE_DIR / "model.onnx",
    "shipped": CACHE_DIR / "model_quantized.onnx",
    "gather-int8": Path("tmp_fresh_gather_v2/model_quantized.onnx"),
}

PROBE_CODE = """
import os, psutil, numpy as np, onnxruntime as ort
from tokenizers import Tokenizer
from pathlib import Path

proc = psutil.Process(os.getpid())
tok = Tokenizer.from_file(r"{tok_path}")
sess = ort.InferenceSession(r"{model_path}", providers=["CPUExecutionProvider"])
rss_load_mib = proc.memory_info().rss / (1024 * 1024)

mode = "{mode}"
n_sents = {n_sents}
batch_cap = {batch_cap}

if mode == "short":
    ctx = "The Eiffel Tower is located in Paris and was completed in 1889."
    resp = "The Eiffel Tower is in Paris."
    e = tok.encode(ctx, resp)
    ids = np.array([e.ids[:512]], dtype=np.int64)
    m = np.array([e.attention_mask[:512]], dtype=np.int64)
    n_windows = 1
    for _ in range(5):
        sess.run(None, {{"input_ids": ids, "attention_mask": m}})
else:
    sentences = [
        f"Sentence {{i}} describes telemetry parameter {{i * 3}} measured at station Alpha."
        for i in range(n_sents)
    ]
    resp = "Telemetry parameter 3 was measured at station Alpha."
    chunks = []
    for start in range(0, len(sentences), 2):
        chunks.append(" ".join(sentences[start:start + 3]))
        if start + 3 >= len(sentences):
            break
    n_windows = len(chunks)
    bs = batch_cap if batch_cap > 0 else len(chunks)
    for start in range(0, len(chunks), bs):
        b = chunks[start:start + bs]
        encs = [tok.encode(c, resp) for c in b]
        ids_list = [x.ids[:512] for x in encs]
        mask_list = [x.attention_mask[:512] for x in encs]
        max_w = max(len(x) for x in ids_list)
        input_ids = np.array([x + [0] * (max_w - len(x)) for x in ids_list], dtype=np.int64)
        attn_mask = np.array([x + [0] * (max_w - len(x)) for x in mask_list], dtype=np.int64)
        sess.run(None, {{"input_ids": input_ids, "attention_mask": attn_mask}})

mi = proc.memory_info()
rss_after_mib = mi.rss / (1024 * 1024)
peak_wset_mib = getattr(mi, "peak_wset", mi.rss) / (1024 * 1024)
size_mib = Path(r"{model_path}").stat().st_size / (1024 * 1024)
print(f"{{size_mib:.2f}},{{n_windows}},{{rss_load_mib:.2f}},{{rss_after_mib:.2f}},{{peak_wset_mib:.2f}}")
"""


def main() -> None:
    print_report_header(MODELS)
    configs = [
        ("short", 1, 1, "short_input"),
        ("long", 45, 8, "long_22win_batch8"),
        ("long", 45, 0, "long_22win_unbatched"),
        ("long", 119, 8, "long_59win_batch8"),
        ("long", 119, 0, "long_59win_unbatched"),
    ]

    rows = []
    print("\n--- ISOLATED SUBPROCESS RSS (psutil peak_wset, MiB) ---")
    for m_name, m_path in MODELS.items():
        for mode, n_sents, bcap, label in configs:
            code = PROBE_CODE.format(
                tok_path=str(CACHE_DIR / "tokenizer.json"),
                model_path=str(m_path),
                mode=mode,
                n_sents=n_sents,
                batch_cap=bcap,
            )
            out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
            sz, nwin, rss_load, rss_after, peak_wset = out.split(",")
            rows.append({
                "model": m_name,
                "size_mib": sz,
                "config": label,
                "windows": nwin,
                "batch_cap": bcap,
                "rss_load_mib": rss_load,
                "rss_after_mib": rss_after,
                "peak_wset_mib": peak_wset,
            })
            print(
                f"  {m_name:<12} | {label:<22} | win={nwin:>2} | load={float(rss_load):>6.1f} MiB | "
                f"after={float(rss_after):>6.1f} MiB | peak_wset={float(peak_wset):>6.1f} MiB"
            )

    out_csv = Path("reports/rss_isolated.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {out_csv}")


if __name__ == "__main__":
    main()
