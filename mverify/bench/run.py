"""Run MedRAX (setup A) or self-verifying MedRAX (setup B) on a frozen ChestAgentBench subset.

Uses MedRAX's own agent, tools, system prompt, task wording and answer parsing (pinned commit,
see MEDRAX_COMMIT); only the backbone is swapped for an OpenAI-compatible local server
(Ollama or vLLM on Colab). Output is one JSONL line per question; reruns resume.

  A: MedRAX as published (forced A-F answer).
  B: MedRAX + an instruction to check its answer against the tool outputs and reply ABSTAIN
     when it cannot confirm it. If it abstains we still ask for a forced letter, so B has both
     a selective answer and a forced answer.

  python -m mverify.bench.run --medrax-dir MedRAX --data-dir DATA --split-file splits/cab_subset.json \
      --split test --setup A --model qwen2.5vl:7b --out runs/A_test.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from .common import load_metadata, rows_in_split, qid, categories, image_paths, read_jsonl, append_jsonl

DEFAULT_TOOLS = ["ChestXRayClassifierTool", "ChestXRaySegmentationTool", "ChestXRayReportGeneratorTool"]

SELF_VERIFY_INSTRUCTIONS = (
    "Before giving your final answer, check the option you chose against the tool outputs and "
    "the image. If a tool contradicts the chosen option, or you cannot confirm it, do not guess: "
    'answer "ABSTAIN" instead of a letter.'
)
ANSWER_FORMAT = {
    "A": 'When you are done, end your response with a JSON object on its own line, in exactly '
         'this format:\n{"final_answer": "<one letter, A-F>"}',
    "B": 'When you are done, end your response with a JSON object on its own line, in exactly '
         'this format:\n{"final_answer": "<one letter, A-F, or ABSTAIN>"}',
}
FORCED_FOLLOWUP = ('If you had to choose the best option, respond with only the JSON object '
                   '{"final_answer": "<one letter, A-F>"} and nothing else.')


MAX_IMAGE_SIDE = 1024   # longest side of the copy sent to the backbone (tools read the original file)


def model_image_url(path: str, max_side: int = MAX_IMAGE_SIDE) -> str:
    """Image for the backbone as a PNG data URL: first frame, RGB (16-bit/float scaled to 8-bit grey),
    longest side <= max_side. MedRAX's own encoder sends the raw bytes typed by file extension, which
    model servers may reject (GIF/TIFF/16-bit) and which at full resolution can take thousands of
    context tokens per image. GPT-4o, MedRAX's original backbone, also downscales on the server side."""
    import base64
    import io

    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        im.seek(0)
        if im.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
            a = np.asarray(im, dtype=np.float64)
            a = a[:, :, 0] if a.ndim == 3 else a
            lo, hi = float(a.min()), float(a.max())
            im = Image.fromarray(((a - lo) / (hi - lo) * 255 if hi > lo else a * 0).astype(np.uint8)).convert("RGB")
        else:
            im = im.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _import_medrax(medrax_dir: str):
    medrax_dir = os.path.abspath(medrax_dir)
    if medrax_dir not in sys.path:
        sys.path.insert(0, medrax_dir)
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage  # noqa: F401
    from experiments.ace_medrax.generator import (SerializedToolAgent, TASK_INSTRUCTIONS,
                                                   encode_image_as_data_url, format_trace,
                                                   parse_final_json)
    from experiments.ace_medrax.data import extract_letter
    return dict(SerializedToolAgent=SerializedToolAgent, TASK_INSTRUCTIONS=TASK_INSTRUCTIONS,
                encode=encode_image_as_data_url, format_trace=format_trace,
                parse_final_json=parse_final_json, extract_letter=extract_letter,
                AIMessage=AIMessage, HumanMessage=HumanMessage, SystemMessage=SystemMessage)


class Runner:
    def __init__(self, medrax_dir, model, base_url, tools, device="cuda", model_dir=None,
                 temperature=0.2, max_steps=30, send_images=True, setup="A", api_key="local"):
        self.m = _import_medrax(medrax_dir)
        from langchain_openai import ChatOpenAI
        from main import build_tools
        from medrax.utils import load_prompts_from_file
        self.setup, self.max_steps, self.send_images, self.model = setup, max_steps, send_images, model
        built = build_tools(tools, model_dir=model_dir or os.path.expanduser("~/.cache/huggingface/hub"),
                            temp_dir="/tmp/medrax_tmp", device=device)
        llm = ChatOpenAI(model=model, temperature=temperature, base_url=base_url, api_key=api_key,
                         timeout=600, max_retries=2)
        self.agent = self.m["SerializedToolAgent"](llm, tools=list(built.values()), system_prompt="",
                                                   log_tools=False, checkpointer=None,
                                                   tool_lock=threading.Lock())
        self.system = load_prompts_from_file(
            os.path.join(os.path.abspath(medrax_dir), "medrax/docs/system_prompts.txt"))["MEDICAL_ASSISTANT"]

    def messages(self, question, images):
        m = self.m
        text = m["TASK_INSTRUCTIONS"]
        if self.setup == "B":
            text += " " + SELF_VERIFY_INSTRUCTIONS
        text += f"\n{question}\n\nImages (local paths, for tools):\n" + "\n".join(f"- {p}" for p in images)
        text += "\n\n" + ANSWER_FORMAT[self.setup]
        content = [{"type": "text", "text": text}]
        if self.send_images:
            content += [{"type": "image_url", "image_url": {"url": model_image_url(p)}} for p in images]
        return [m["SystemMessage"](content=self.system), m["HumanMessage"](content=content)]

    def _final(self, msgs):
        last = msgs[-1].content if msgs else ""
        if isinstance(last, list):
            last = " ".join(x.get("text", "") for x in last if isinstance(x, dict))
        p = self.m["parse_final_json"](last)
        raw = str(p.get("final_answer", "")).strip() if p else ""
        if raw.upper().startswith("ABSTAIN"):
            return "ABSTAIN"
        return self.m["extract_letter"](raw) or ""

    def answer(self, row, data_dir):
        m, imgs = self.m, image_paths(row, data_dir)
        rec = {"question_id": qid(row), "case_id": str(row["case_id"]), "categories": categories(row),
               "answer": row["answer"], "images": imgs, "setup": self.setup, "model": self.model,
               "pred": "", "pred_forced": "", "abstained": False, "followup": False, "error": None}
        t0, msgs = time.time(), []
        try:
            cfg = {"recursion_limit": self.max_steps}
            msgs = self.agent.workflow.invoke({"messages": self.messages(row["question"], imgs)}, cfg)["messages"]
            first = self._final(msgs)
            rec["pred"] = first
            rec["abstained"] = first == "ABSTAIN"
            if first in ("", "ABSTAIN"):
                rec["followup"] = True
                msgs = self.agent.workflow.invoke(
                    {"messages": msgs + [m["HumanMessage"](content=FORCED_FOLLOWUP)]}, cfg)["messages"]
                forced = self._final(msgs)
                rec["pred_forced"] = forced if forced != "ABSTAIN" else ""
            else:
                rec["pred_forced"] = first
        except Exception as e:  # noqa: BLE001 - record and continue
            rec["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        rec["duration"] = round(time.time() - t0, 1)
        rec["tools_used"] = [c["name"] for x in msgs if isinstance(x, m["AIMessage"]) for c in (x.tool_calls or [])]
        rec["trace"] = m["format_trace"](msgs, 800)[-6000:] if msgs else ""
        return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--medrax-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--split", default="test", choices=["test", "tune"])
    ap.add_argument("--setup", default="A", choices=["A", "B"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"))
    ap.add_argument("--tools", default=",".join(DEFAULT_TOOLS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke test)")
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = rows_in_split(load_metadata(a.data_dir), json.load(open(a.split_file)), a.split)
    if a.limit:
        rows = rows[:a.limit]
    done = {r["question_id"]: r for r in read_jsonl(a.out)}
    todo = [r for r in rows if qid(r) not in done or (a.retry_errors and done[qid(r)].get("error"))]
    print(f"{len(rows)} questions, {len(rows) - len(todo)} already done, {len(todo)} to run")
    if not todo:
        return
    runner = Runner(a.medrax_dir, a.model, a.base_url, a.tools.split(","), a.device, a.model_dir, setup=a.setup)
    t0, n, n_err = time.time(), 0, 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(runner.answer, r, a.data_dir): r for r in todo}
        for f in as_completed(futs):
            rec = f.result()
            append_jsonl(a.out, rec)
            n += 1
            n_err += bool(rec.get("error"))
            if n_err <= 3 and rec.get("error"):
                print("agent error on", rec["question_id"], "->", str(rec["error"])[:300], flush=True)
            if n == n_err and n >= 6:   # nothing has worked: server down, wrong model tag, broken install
                for x in futs: x.cancel()
                raise SystemExit(f"the first {n} questions all failed; stopping. Fix the cause, then rerun "
                                 f"with --retry-errors (finished answers are kept)")
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"{n}/{len(todo)}  {el / n:.1f}s/q  eta {(len(todo) - n) * el / n / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
