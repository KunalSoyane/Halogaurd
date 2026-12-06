"""Downloads a 100-pair sample (50 faithful, 50 hallucinated) from the official HaluEval benchmark."""
import json
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json"
OUT_PATH = Path("tests/golden_dataset/halueval_benchmark_pairs.jsonl")

def main():
    print(f"Streaming from {URL}...")
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    pairs = []
    
    with urllib.request.urlopen(req, timeout=30) as resp:
        # Take 50 QA examples, generating 50 faithful (label=0) and 50 hallucinated (label=1)
        count = 0
        for line in resp:
            line_str = line.decode("utf-8").strip()
            if not line_str:
                continue
            data = json.loads(line_str)
            context = data["knowledge"].strip()
            prompt = data["question"].strip()
            right = data["right_answer"].strip()
            hallu = data["hallucinated_answer"].strip()
            
            if not context or not right or not hallu:
                continue
                
            # Add faithful pair
            pairs.append({
                "context": context,
                "prompt": prompt,
                "response": right,
                "label": 0,
                "source": "HaluEval_qa_faithful"
            })
            # Add hallucinated pair
            pairs.append({
                "context": context,
                "prompt": prompt,
                "response": hallu,
                "label": 1,
                "source": "HaluEval_qa_hallucinated"
            })
            count += 1
            if count >= 50:
                break
                
    OUT_PATH.write_text("\n".join(json.dumps(p) for p in pairs) + "\n", encoding="utf-8")
    print(f"Successfully saved {len(pairs)} pairs to {OUT_PATH}")

if __name__ == "__main__":
    main()
