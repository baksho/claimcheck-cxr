"""Tiny OpenAI-compatible chat server for the end-to-end pipeline test (no real model).

Turn 1: calls the classifier tool on the first listed image. Turn 2: answers with a letter
chosen by hashing the question (setup B prompts get ABSTAIN for a third of questions). A forced
follow-up gets a letter. This only exercises plumbing; its answers mean nothing.
"""
import hashlib
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


def _text(m):
    c = m.get("content")
    if isinstance(c, list):
        return " ".join(x.get("text", "") for x in c if isinstance(x, dict))
    return c or ""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = body["messages"]
        user = next(_text(m) for m in msgs if m["role"] == "user")
        h = int(hashlib.md5(user.encode()).hexdigest(), 16)
        letter = "ABCDEF"[h % 4]
        last = _text(msgs[-1])
        if "tools" not in body:      # plain VLM call from mverify.vlm.OpenAICompatVLM
            rep = {"report": "Mock read.", "findings": [{"finding": "cardiomegaly", "present": True},
                   {"finding": "pleural effusion", "present": True, "laterality": "right"},
                   {"finding": "pneumothorax", "present": False}]}
            msg, fin = {"role": "assistant", "content": json.dumps(rep)}, "stop"
        elif not any(m["role"] == "tool" for m in msgs) and "If you had to choose" not in last:
            mm = re.search(r"^- (\S+)$", user, re.M) or re.search(r"(/\S+\.(?:png|jpe?g))", user)
            img = mm.group(1)
            msg = {"role": "assistant", "content": "", "tool_calls": [{
                "id": f"call_{h % 10**6}", "type": "function",
                "function": {"name": "chest_xray_classifier", "arguments": json.dumps({"image_path": img})}}]}
            fin = "tool_calls"
        elif "If you had to choose" in last:
            msg, fin = {"role": "assistant", "content": json.dumps({"final_answer": letter})}, "stop"
        else:
            ans = "ABSTAIN" if ("ABSTAIN" in user and h % 3 == 0) else letter
            msg = {"role": "assistant", "content": f"The tool output supports option {ans}.\n"
                                                   + json.dumps({"final_answer": ans})}
            fin = "stop"
        out = {"id": "mock", "object": "chat.completion", "created": 0, "model": body.get("model", "mock"),
               "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
               "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8765), H).serve_forever()
