"""Inspect nodes in DeBERTa-v3 ONNX graph related to position and MatMul."""
import onnx

model = onnx.load("C:/Users/Kunal/AppData/Local/haloguard/haloguard/Cache/models/nli-deberta-v3-small/model.onnx")
print(f"Total graph nodes: {len(model.graph.node)}")

pos_nodes = []
matmul_nodes = []

for node in model.graph.node:
    if "pos" in node.name.lower() or any("pos" in inp.lower() for inp in node.input):
        pos_nodes.append(node)
    if node.op_type in ("MatMul", "Gemm"):
        matmul_nodes.append(node)

print(f"Position-related nodes ({len(pos_nodes)}):")
for n in pos_nodes[:20]:
    print(f"  [{n.op_type}] name='{n.name}' inputs={n.input}")

print(f"\nMatMul/Gemm nodes ({len(matmul_nodes)}):")
for n in matmul_nodes[:20]:
    print(f"  [{n.op_type}] name='{n.name}'")
