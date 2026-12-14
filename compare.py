import json
import os
import time

from demo import SAMPLES
from extractor import ExtractionError, extract, resolve_model

PROVIDERS = {"anthropic": "ANTHROPIC_API_KEY", "nvidia": "NVIDIA_API_KEY"}

if __name__ == "__main__":
    active = [p for p, key in PROVIDERS.items() if os.getenv(key)]
    if not active:
        raise SystemExit("هیچ API key تنظیم نشده است.")

    rows, raw = [], {}
    for prov in active:
        model = resolve_model(prov)
        for sid, text in SAMPLES:
            t0 = time.perf_counter()
            try:
                out, status = extract(text, provider=prov).model_dump(), "ok"
            except ExtractionError as e:
                out, status = {"error": str(e)}, "failed"
            dt = time.perf_counter() - t0
            raw[f"{prov}/{sid}"] = {
                "model": model,
                "seconds": round(dt, 2),
                "output": out,
            }
            price = out.get("price") if status == "ok" else None
            rows.append(
                (
                    sid,
                    prov,
                    model,
                    status,
                    f"{dt:.1f}s",
                    out.get("name") if status == "ok" else "-",
                    f'{price["amount"]:g} {price["currency"]}' if price else "null",
                )
            )

    with open("compare_results.json", "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=2)
    lines = [
        "| نمونه | provider | مدل | وضعیت | زمان | name | price |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    open("compare.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
