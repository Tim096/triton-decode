"""Print the results of run.sh as Markdown tables."""

import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1])]
rows = [r for r in rows if "engine" in r]
engines = list(dict.fromkeys(r["engine"] for r in rows))
for title, labels in (("int4", ("int4", "Q4_0")), ("fp16", ("fp16", "F16"))):
    print(f"\n{title}, ms per token\n")
    print("| context | " + " | ".join(engines) + " |")
    print("|---" * (len(engines) + 1) + "|")
    for context in sorted({r["context"] for r in rows}):
        ms = {r["engine"]: r["ms"] for r in rows if r["context"] == context and r["weights"] in labels}
        print(f"| {context} | " + " | ".join(f"{ms[e]:.2f}" if e in ms else "" for e in engines) + " |")
