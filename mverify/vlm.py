"""VLM backends. The agent only needs `answer(question, image_paths) -> str`.

* OllamaVLM  - any vision model served by a local Ollama (http://localhost:11434).
               Uses POST /api/generate with base64 "images" and format="json".
               Check the exact model tag you pulled with `ollama list`.
* OpenAICompatVLM - any OpenAI-compatible /v1/chat/completions server with vision
               (Ollama's /v1, vLLM, LM Studio). Images go as base64 data URLs.
* TextVLM    - you paste a report produced by any VLM (MedGemma, GPT, CheXagent ...).
* ScriptedVLM- fixed outputs keyed by image file name, for offline demos/tests.
"""
from __future__ import annotations

import base64
import json
import os
import urllib.request

PROMPT = """You are assisting with a chest X-ray read. {ctx}
Question: {question}

Respond ONLY with JSON of the form:
{{"report": "<2-4 sentence impression>",
  "findings": [{{"finding": "<e.g. pleural effusion, pneumothorax, consolidation, lung opacity,
                 atelectasis, edema, cardiomegaly, nodule>",
                 "present": true|false,
                 "laterality": "left"|"right"|"bilateral"|null,
                 "change": "new"|"worse"|"better"|"stable"|"resolved"|null}}]}}
List both positive and important negative findings. Use the patient's left/right."""


class OllamaVLM:
    def __init__(self, model: str, host: str = "http://localhost:11434", timeout: int = 300):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        self.name = f"ollama:{model}"

    def answer(self, question: str, image_paths: list[str]) -> str:
        ctx = ("The first image is the PRIOR study, the second is the CURRENT study; "
               "describe changes from prior to current." if len(image_paths) == 2
               else "One frontal chest radiograph is attached.")
        imgs = [base64.b64encode(open(p, "rb").read()).decode() for p in image_paths]
        body = json.dumps({"model": self.model, "prompt": PROMPT.format(ctx=ctx, question=question),
                           "images": imgs, "stream": False, "format": "json",
                           "options": {"temperature": 0}}).encode()
        req = urllib.request.Request(f"{self.host}/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["response"]


def _data_url(path: str) -> str:
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png"}.get(ext, "png")
    return f"data:image/{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()


class OpenAICompatVLM:
    def __init__(self, model: str, base_url: str = "http://localhost:11434/v1", api_key: str = "local",
                 timeout: int = 600, temperature: float = 0.0):
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.timeout, self.temperature = timeout, temperature
        self.name = f"{model}"

    def answer(self, question: str, image_paths: list[str]) -> str:
        ctx = ("The first image is the PRIOR study, the second is the CURRENT study; "
               "describe changes from prior to current." if len(image_paths) == 2
               else "One frontal chest radiograph is attached.")
        content = [{"type": "text", "text": PROMPT.format(ctx=ctx, question=question)}]
        content += [{"type": "image_url", "image_url": {"url": _data_url(p)}} for p in image_paths]
        body = json.dumps({"model": self.model, "temperature": self.temperature,
                           "messages": [{"role": "user", "content": content}]}).encode()
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body,
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]


class TextVLM:
    def __init__(self, text: str, name: str = "pasted report"):
        self.text, self.name = text, name

    def answer(self, question, image_paths):
        return self.text


class ScriptedVLM:
    def __init__(self, path: str, variant: str = "read"):
        self.table = json.load(open(path))
        self.variant = variant
        self.name = f"scripted:{variant}"

    def answer(self, question, image_paths):
        key = os.path.basename(image_paths[-1])
        return self.table[key][self.variant]
