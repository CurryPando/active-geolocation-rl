"""Run a frozen VLM over a bundle of prompts. Self-contained: inlined into notebooks/kaggle/vlm_probe.ipynb.

    python vlm_runner.py --bundle DIR --out DIR --model Qwen/Qwen3.5-4B --blocks 0 1 2 --worker 0/2

The bundle has jobs.jsonl (id, block, kind, images, prompt, max_new) and the images, as images.zip or an
unpacked folder (Kaggle unpacks uploaded zips). One process per worker; each appends to gen_<worker>.jsonl and
skips ids already in any gen_*.jsonl, so an interrupted run resumes. Blocks run in the order given, and the time
budget is the only stopping rule. Decoding is greedy.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import time
import zipfile
from pathlib import Path


def read_jsonl(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # a line cut off when the session died
            continue
    return rows


def find_bundle(root) -> Path:
    hits = sorted(Path(root).rglob("jobs.jsonl"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one jobs.jsonl under {root}, found {len(hits)}")
    return hits[0].parent


class Images:
    def __init__(self, bundle):
        bundle = Path(bundle)
        z = bundle / "images.zip"
        self.zip = zipfile.ZipFile(z) if z.is_file() else None
        self.paths = {} if self.zip else {p.name: p for p in bundle.rglob("*.jpg")}

    def __call__(self, name):
        from PIL import Image

        raw = self.zip.read(name) if self.zip else self.paths[name].read_bytes()
        return Image.open(io.BytesIO(raw)).convert("RGB")


def done_ids(out) -> set:
    return {r["id"] for p in Path(out).glob("gen_*.jsonl") for r in read_jsonl(p)}


def plan(jobs, blocks, worker: int, n_workers: int, done, chunk: int = 256):
    """This worker's remaining jobs. Within a chunk they are sorted by size, so batches need little padding."""
    todo = []
    for b in blocks:
        mine = [j for j in jobs if j["block"] == b][worker::n_workers]
        mine = [j for j in mine if j["id"] not in done]
        for s in range(0, len(mine), chunk):
            todo += sorted(mine[s : s + chunk], key=lambda j: (j["kind"], len(j["images"]), len(j["prompt"])))
    return todo


def batches(todo, sizes):
    """Consecutive jobs of the same block, kind and image count, at most sizes[kind] each."""
    batch = []
    for j in todo:
        key = (j["block"], j["kind"], len(j["images"]))
        if batch and (key != batch_key or len(batch) >= sizes[j["kind"]]):
            yield batch
            batch = []
        batch_key = key
        batch.append(j)
    if batch:
        yield batch


class VLM:
    def __init__(self, name, dtype="float16", device_map="cuda:0"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(name)
        self.proc.tokenizer.padding_side = "left"
        direct = device_map == "auto" or importlib.util.find_spec("accelerate") is not None
        kw = {"device_map": device_map} if direct else {}  # with accelerate, weights load straight onto the GPU
        self.model = AutoModelForImageTextToText.from_pretrained(name, dtype=getattr(torch, dtype), **kw).eval()
        if not direct:
            self.model.to(device_map)

    def inputs(self, jobs, load):
        texts = []
        for j in jobs:
            content = [{"type": "image"} for _ in j["images"]] + [{"type": "text", "text": j["prompt"]}]
            texts.append(self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                       add_generation_prompt=True, enable_thinking=False))
        ims = [[load(n) for n in j["images"]] for j in jobs]
        kw = {"images": ims} if any(ims) else {}
        return self.proc(text=texts, padding=True, return_tensors="pt", **kw).to(self.model.device)

    def finite(self, jobs, load) -> bool:
        """False if the logits overflow, which can happen in fp16 for models released in bf16."""
        with self.torch.inference_mode():
            return bool(self.torch.isfinite(self.model(**self.inputs(jobs, load)).logits[:, -1]).all())

    def generate(self, jobs, load):
        x = self.inputs(jobs, load)
        cap = max(j["max_new"] for j in jobs)
        with self.torch.inference_mode():
            y = self.model.generate(**x, max_new_tokens=cap, do_sample=False)
        new = y[:, x["input_ids"].shape[1]:]
        stop = self.model.generation_config.eos_token_id
        stop = set(stop if isinstance(stop, (list, tuple)) else [stop])
        out = []
        for j, row in zip(jobs, new.tolist()):
            n = next((i for i, t in enumerate(row) if t in stop), len(row))
            out.append({"id": j["id"], "text": self.proc.tokenizer.decode(row[:n], skip_special_tokens=True),
                        "n_new": n, "capped": n == len(row) and n >= cap})
        return out


def load_vlm(name, dtype, device_map, probe, load) -> tuple:
    vlm = VLM(name, dtype, device_map)
    if dtype == "float16" and not vlm.finite(probe, load):
        print("fp16 logits are not finite; reloading in bfloat16 (slower on T4)", flush=True)
        import gc

        torch = vlm.torch
        del vlm
        gc.collect()
        torch.cuda.empty_cache()
        dtype = "bfloat16"
        vlm = VLM(name, dtype, device_map)
        if not vlm.finite(probe, load):
            raise RuntimeError("logits are not finite in bfloat16 either")
    return vlm, dtype


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--blocks", nargs="+", required=True)
    ap.add_argument("--worker", default="0/1")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--device-map", default="cuda:0", help='"auto" spreads one model over all visible GPUs')
    ap.add_argument("--batch-h3", type=int, default=32)
    ap.add_argument("--batch-h6", type=int, default=24)
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)

    t0 = time.time()
    worker, n = map(int, a.worker.split("/"))
    bundle, out = Path(a.bundle), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = plan(read_jsonl(bundle / "jobs.jsonl"), a.blocks, worker, n, done_ids(out))[: a.limit]
    print(f"[{a.worker}] {a.model}: {len(todo)} jobs left", flush=True)
    if not todo:
        return
    load = Images(bundle)
    sizes = {"h3": a.batch_h3, "h6": a.batch_h6}
    probe = max(todo, key=lambda j: len(j["images"]))
    vlm, dtype = load_vlm(a.model, a.dtype, a.device_map, [probe], load)
    (out / f"meta_{worker}.json").write_text(json.dumps({**vars(a), "dtype_used": dtype}), encoding="utf-8")
    print(f"[{a.worker}] model ready in {dtype} after {time.time() - t0:.0f} s; generating", flush=True)
    t_gen, t_print, k, n_batch = time.time(), 0.0, 0, 0
    with (out / f"gen_{worker}.jsonl").open("a", encoding="utf-8") as fh:
        if fh.tell():
            fh.write("\n")  # a worker killed mid-line must not swallow the next answer; blank lines are skipped
        for batch in batches(todo, sizes):
            if (time.time() - t0) / 3600 > a.hours:
                print(f"[{a.worker}] time budget reached with {len(todo) - k} jobs left", flush=True)
                break
            t = time.time()
            try:
                rows = vlm.generate(batch, load)
            except vlm.torch.cuda.OutOfMemoryError:
                vlm.torch.cuda.empty_cache()
                sizes[batch[0]["kind"]] = max(1, len(batch) // 2)
                print(f"[{a.worker}] out of memory; {batch[0]['kind']} batch size -> {sizes[batch[0]['kind']]}", flush=True)
                rows = [r for j in batch for r in vlm.generate([j], load)]
            for r in rows:
                r.update(block=batch[0]["block"], sec=round((time.time() - t) / len(batch), 3))
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            k, n_batch, now = k + len(batch), n_batch + 1, time.time()
            if n_batch <= 5 or now - t_print > 60 or k == len(todo):  # a silent run looks like a hung one
                print(f"[{a.worker}] {k}/{len(todo)} answers, {now - t_gen:.0f} s, last batch: {len(batch)} "
                      f"{batch[0]['kind']} in {now - t:.0f} s", flush=True)
                t_print = now


if __name__ == "__main__":
    main()
