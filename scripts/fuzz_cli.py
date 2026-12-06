import subprocess
import sys

cli_cases = [
    ("No arguments", []),
    ("Missing prompt", ["check", "--response", "hello"]),
    ("Missing response", ["check", "--prompt", "hello"]),
    ("Non-existent context file", ["check", "-p", "q", "-r", "a", "-c", "nonexistent_file_123.txt"]),
    ("Empty context file", ["check", "-p", "q", "-r", "a", "-c", "empty_ctx.txt"]),
    ("Invalid threshold > 1.0", ["check", "-p", "q", "-r", "a", "--threshold", "1.5"]),
    ("Invalid block_threshold < threshold", ["check", "-p", "q", "-r", "a", "--threshold", "0.8", "--block-threshold", "0.5"]),
    ("JSON output with invalid threshold", ["check", "-p", "q", "-r", "a", "--threshold", "1.5", "--json"]),
]

# Create empty_ctx.txt
with open("empty_ctx.txt", "w") as f:
    pass

for name, args in cli_cases:
    cmd = [sys.executable, "-m", "haloguard"] + args
    res = subprocess.run(cmd, capture_output=True, text=True)
    out_msg = (res.stdout.strip() or res.stderr.strip()).splitlines()
    first_line = out_msg[0] if out_msg else ""
    print(f"{name:<40}: exit={res.returncode} -> {first_line[:60]}")
