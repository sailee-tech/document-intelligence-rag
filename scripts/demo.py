"""Start the server first, then: python scripts/demo.py"""
from pathlib import Path

import httpx

with httpx.Client(base_url="http://127.0.0.1:8000", timeout=120) as c:
    with Path("data/sample/acme_handbook.pdf").open("rb") as f:
        print(c.post("/documents", files={"file": ("acme_handbook.pdf", f)}).json())
    for q in ["How many days of annual leave do employees get?",
              "When must a lost laptop be reported?",
              "What is the CEO's favourite colour?"]:
        r = c.post("/ask", json={"question": q}).json()
        print(f"\nQ: {q}\nA: {r.get('answer', r)}")
        for s in r.get("sources", []):
            print(f"   [{s['id']}] {s['file']} p.{s['page']}")
