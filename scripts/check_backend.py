"""Check that an OpenAI-compatible server can serve as MedRAX's backbone.

MedRAX needs two things from the model: it must accept images, and it must emit tool calls
in the OpenAI format. Not every vision model / server combination does the second, so test
before spending GPU hours.

  python scripts/check_backend.py --base-url http://localhost:11434/v1 --models qwen2.5vl:7b,qwen2.5vl:3b
Exit code 0 if at least one model passes both checks; prints which.
"""
import argparse
import base64
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "..", "data", "samples", "00000001_000.png")
TOOL = {"type": "function", "function": {
    "name": "chest_xray_classifier",
    "description": "Classifies a chest X-ray and returns a probability for 18 findings.",
    "parameters": {"type": "object", "properties": {"image_path": {"type": "string"}}, "required": ["image_path"]}}}


def post(url, body, key, timeout=600):
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def check(base, model, key):
    url = base.rstrip("/") + "/chat/completions"
    img = "data:image/png;base64," + base64.b64encode(open(IMG, "rb").read()).decode()
    res = {"model": model}
    t = time.time()
    try:
        r = post(url, {"model": model, "temperature": 0, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Is the heart enlarged on this chest X-ray? Answer in one sentence."},
            {"type": "image_url", "image_url": {"url": img}}]}]}, key)
        res["vision"] = r["choices"][0]["message"]["content"][:200]
        res["vision_ok"] = bool(res["vision"].strip())
    except Exception as e:  # noqa: BLE001
        res["vision_ok"], res["vision"] = False, f"{type(e).__name__}: {e}"
    res["vision_s"] = round(time.time() - t, 1)
    t = time.time()
    try:
        r = post(url, {"model": model, "temperature": 0, "tools": [TOOL], "messages": [
            {"role": "system", "content": "You are a radiology assistant. Use tools when helpful."},
            {"role": "user", "content": [
                {"type": "text", "text": "Run the chest X-ray classifier on /data/cxr_001.png and tell me the result."},
                {"type": "image_url", "image_url": {"url": img}}]}]}, key)
        calls = r["choices"][0]["message"].get("tool_calls") or []
        res["tool_calls"] = [c["function"]["name"] + " " + c["function"]["arguments"] for c in calls]
        res["tools_ok"] = any(c["function"]["name"] == "chest_xray_classifier" and
                              "image_path" in json.loads(c["function"]["arguments"] or "{}") for c in calls)
        if not res["tools_ok"]:
            res["tool_text"] = (r["choices"][0]["message"].get("content") or "")[:200]
    except Exception as e:  # noqa: BLE001
        res["tools_ok"], res["tool_calls"] = False, f"{type(e).__name__}: {e}"
    res["tools_s"] = round(time.time() - t, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"))
    ap.add_argument("--models", required=True, help="comma-separated")
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "local"))
    a = ap.parse_args()
    passed = []
    for m in a.models.split(","):
        r = check(a.base_url, m.strip(), a.api_key)
        print(json.dumps(r, indent=1))
        if r["vision_ok"] and r["tools_ok"]:
            passed.append(m.strip())
    print("PASS:" if passed else "NO MODEL PASSED BOTH CHECKS", ", ".join(passed))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
