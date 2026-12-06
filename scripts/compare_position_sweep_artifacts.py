"""Item 8: Compare position-projection sweep artifact vs model_matmul_only.onnx."""
import hashlib
from pathlib import Path

import onnx


def inspect_model(path: Path):
    model = onnx.load(str(path), load_external_data=False)
    nodes = model.graph.node
    op_counts = {}
    for n in nodes:
        op_counts[n.op_type] = op_counts.get(n.op_type, 0) + 1
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    size = path.stat().st_size
    return size, sha, op_counts

def main():
    cache_dir = Path("C:/Users/Kunal/AppData/Local/haloguard/haloguard/Cache/models/nli-deberta-v3-small")
    matmul_only_path = cache_dir / "model_matmul_only.onnx"
    pos_proj_path = Path("tmp_pos_proj_fp32.onnx")

    nodes_to_exclude = []
    for layer in range(6):
        nodes_to_exclude.extend([
            f"/deberta/encoder/layer.{layer}/attention/self/query_proj_1/MatMul",
            f"/deberta/encoder/layer.{layer}/attention/self/key_proj_1/MatMul",
            f"/deberta/encoder/layer.{layer}/attention/self/MatMul_1",
            f"/deberta/encoder/layer.{layer}/attention/self/MatMul_2",
        ])

    print("=== EXCLUDED POSITION PROJECTION NODES (24 TOTAL) ===")
    for n in nodes_to_exclude:
        print(f"  {n}")

    print("\n=== ARTIFACT COMPARISON ===")
    if matmul_only_path.exists():
        size1, sha1, ops1 = inspect_model(matmul_only_path)
        print("model_matmul_only.onnx:")
        print(f"  Path:       {matmul_only_path}")
        print(f"  Size:       {size1:,} bytes ({size1 / (1024*1024):.2f} MiB / {size1 / 1e6:.2f} MB)")
        print(f"  SHA256:     {sha1}")
        print(f"  Op counts:  {ops1}")

    if pos_proj_path.exists():
        size2, sha2, ops2 = inspect_model(pos_proj_path)
        print("\ntmp_pos_proj_fp32.onnx:")
        print(f"  Path:       {pos_proj_path}")
        print(f"  Size:       {size2:,} bytes ({size2 / (1024*1024):.2f} MiB / {size2 / 1e6:.2f} MB)")
        print(f"  SHA256:     {sha2}")
        print(f"  Op counts:  {ops2}")

if __name__ == "__main__":
    main()
