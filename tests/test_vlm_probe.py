"""Phase 3b: belief text, parsing, the Kaggle runner and the H3 / H6 analysis. No network, no project data."""

import importlib.util
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from georl.perception.belief import LogPoolBelief
from georl.vlm import runner
from georl.vlm.probe import belief_text, fuse, h3_prompt, h6_prompt, hypotheses, parse_guess

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["FR|Brittany", "FR|Provence", "DE", "US|Texas"]
CELLS = np.array([[48.0, -3.0], [43.5, 6.0], [51.0, 10.0], [31.0, -99.0]])


def test_fuse_matches_the_belief_class():
    logp = np.log(np.random.default_rng(0).dirichlet(np.ones(4), size=3))
    b = LogPoolBelief(4, alpha=0.36, beta=0.9)
    for row in logp:
        b.add_view(row)
    np.testing.assert_allclose(fuse(logp, 0.36, 0.9), b.probs())


def test_hypotheses_rank_countries_by_mass_and_point_at_their_best_cell():
    hyps = hypotheses(np.array([0.25, 0.2, 0.4, 0.15]), CELLS, KEYS, k=2)
    assert [(h.country, h.region) for h in hyps] == [("France", "Brittany"), ("Germany", "")]
    assert hyps[0].prob == pytest.approx(0.45) and (hyps[0].lat, hyps[0].lon) == (48.0, -3.0)
    text = belief_text(hyps)
    assert "1. France (Brittany): 45%, best point 48.00, -3.00" in text and "All other countries: 15%" in text


def test_prompts_differ_only_where_they_should():
    hyps = hypotheses(np.array([0.25, 0.2, 0.4, 0.15]), CELLS, KEYS)
    assert h3_prompt("belief", hyps) == h3_prompt("swap", hyps)
    assert "France" not in h3_prompt("image") and "France" in h3_prompt("text", hyps)
    shown = belief_text(hyps)
    assert shown in h6_prompt("list", hyps) and shown in h6_prompt("hyp", hyps) and shown not in h6_prompt("top1", hyps)


@pytest.mark.parametrize("text, want", [
    ('Palms.\n{"country": "Brazil", "lat": -19.9, "lon": -43.9}', (-19.9, -43.9)),
    ('{"lat": 1, "lon": 2}\nOn reflection:\n```json\n{"country": "X", "lat": "3.5", "lon": "4"}\n```', (3.5, 4.0)),
    ('{"country": "Chile", "lat": -33.4, "lon": -70.6', (-33.4, -70.6)),
    ("Latitude: 12.5, Longitude: -8", (12.5, -8.0)),
    ('{"lat": 123, "lon": 4}', None),
    ("I do not know.", None),
    ('{"country": "Unknown", "lat": 0.0, "lon": 0.0}', None),  # an abstention, not a guess in the Atlantic
    ('{"country": "Ghana", "lat": 5.6, "lon": 0.0}', (5.6, 0.0)),
])
def test_parse_guess(text, want):
    assert parse_guess(text) == want


def _jobs(n=10):
    return [{"id": f"{k}-{b}-{i}", "block": b, "kind": k, "images": ["a.jpg"] * c, "prompt": "where " * (i % 3 + 1),
             "max_new": 4} for b in ("0", "1") for k, c in (("h3", 1), ("h6", 4)) for i in range(n)]


def test_plan_covers_every_job_once_in_block_order():
    jobs = _jobs()
    parts = [runner.plan(jobs, ["1", "0"], w, 2, {"h3-0-0"}) for w in range(2)]
    ids = [j["id"] for p in parts for j in p]
    assert sorted(ids) == sorted({j["id"] for j in jobs} - {"h3-0-0"}) and len(set(ids)) == len(ids)
    assert all([j["block"] for j in p] == sorted((j["block"] for j in p), reverse=True) for p in parts)
    for b in runner.batches(parts[0], {"h3": 4, "h6": 2}):
        assert len({(j["block"], j["kind"], len(j["images"])) for j in b}) == 1
        assert len(b) <= {"h3": 4, "h6": 2}[b[0]["kind"]]
    assert sum(len(b) for b in runner.batches(parts[0], {"h3": 4, "h6": 2})) == len(parts[0])


def tiny_qwen(path):
    """A random 2-layer Qwen3.5 (one linear-attention, one full-attention layer) with a byte-level tokenizer."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torchvision")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

    special = ["<pad>", "<eos>", "<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"]
    vocab = {t: i for i, t in enumerate([*special, *sorted(pre_tokenizers.ByteLevel.alphabet())])}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>",
                                                additional_special_tokens=special[2:])
    template = ("{% for m in messages %}{% for c in m['content'] %}{% if c['type'] == 'image' %}"
                "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ c['text'] }}{% endif %}{% endfor %}{% endfor %}"
                "{% if enable_thinking is defined and enable_thinking is false %}#{% else %}THINK{% endif %}")
    size = {"shortest_edge": 32 * 32, "longest_edge": 64 * 64}
    kw = {"patch_size": 16, "merge_size": 2, "size": size}
    Qwen3VLProcessor(
                     transformers.Qwen2VLImageProcessor(**kw), fast, transformers.Qwen3VLVideoProcessor(**kw),
                     chat_template=template).save_pretrained(path)
    cfg = transformers.Qwen3_5Config(
        text_config=dict(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_key_head_dim=8,
                         linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
                         layer_types=["linear_attention", "full_attention"], pad_token_id=0, eos_token_id=1),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32,
                           num_position_embeddings=16),
        image_token_id=2, video_token_id=3, vision_start_token_id=4, vision_end_token_id=5)
    transformers.Qwen3_5ForConditionalGeneration(cfg).save_pretrained(path)


def make_bundle(path, jobs):
    from PIL import Image

    path.mkdir(parents=True)
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8)).save(buf, "JPEG")
    with zipfile.ZipFile(path / "images.zip", "w") as z:
        z.writestr("a.jpg", buf.getvalue())
    (path / "jobs.jsonl").write_text("\n".join(map(json.dumps, jobs)), encoding="utf-8")


def test_runner_end_to_end_and_resume(tmp_path, capsys):
    pytest.importorskip("torch")
    tiny_qwen(tmp_path / "model")
    jobs = _jobs(3) + [{"id": "h3-text", "block": "0", "kind": "h3", "images": [], "prompt": "where", "max_new": 4}]
    make_bundle(tmp_path / "in" / "bundle", jobs)
    bundle = runner.find_bundle(tmp_path / "in")
    args = ["--bundle", str(bundle), "--out", str(tmp_path / "out"), "--model", str(tmp_path / "model"), "--dtype",
            "float32", "--device-map", "cpu", "--blocks", "0", "1", "--batch-h3", "2", "--batch-h6", "2"]
    runner.main(args + ["--limit", "4"])
    log = capsys.readouterr().out
    assert "model ready in float32" in log and all(f"[0/1] {k}/4 answers" in log for k in (1, 3, 4))  # every batch
    gen = tmp_path / "out" / "gen_0.jsonl"
    assert len(runner.read_jsonl(gen)) == 4
    with gen.open("a", encoding="utf-8") as fh:  # the session died in the middle of a line
        fh.write('{"id": "h3-0-')
    with zipfile.ZipFile(bundle / "images.zip") as z:  # Kaggle unpacks uploaded zips
        z.extractall(bundle / "images")
    (bundle / "images.zip").unlink()
    with gen.open("a", encoding="utf-8") as fh:
        fh.write("\n")
    runner.main(args)
    rows = runner.read_jsonl(gen)
    assert sorted(r["id"] for r in rows) == sorted(j["id"] for j in jobs)
    assert all(0 <= r["n_new"] <= 4 and isinstance(r["text"], str) for r in rows)


def test_batched_logits_match_single_ones_and_thinking_is_off(tmp_path):
    """Left padding must not leak into the linear-attention state; the template must get enable_thinking=False."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    tiny_qwen(tmp_path / "model")
    jobs = [j for j in _jobs(3) if j["kind"] == "h3" and j["block"] == "0"]
    make_bundle(tmp_path / "b", jobs)
    load = runner.Images(tmp_path / "b")
    vlm = runner.VLM(str(tmp_path / "model"), "float32", "cpu")
    x = vlm.inputs(jobs, load)
    assert (x["attention_mask"] == 0).any() and (x["attention_mask"][:, -1] == 1).all()
    texts = vlm.proc.tokenizer.batch_decode(x["input_ids"])
    assert all(t.endswith("where #") for t in texts)
    with torch.inference_mode():
        batched = vlm.model(**x).logits[:, -1]
        single = torch.cat([vlm.model(**vlm.inputs([j], load)).logits[:, -1] for j in jobs])
    torch.testing.assert_close(batched, single, atol=1e-4, rtol=1e-3)


# ------------------------------------------------------------------ analysis
def _analyse():
    spec = importlib.util.spec_from_file_location("phase3b_analyse", ROOT / "scripts" / "phase3b" / "analyse.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _table(answer, n_loc=40):
    """Fake answered jobs. The truth is (0, 0), the decoder is 10 degrees off; `answer(kind, arm, group)` -> lat."""
    pd = pytest.importorskip("pandas")
    rows = []

    def add(kind, arm, group, loc, head):
        lat = answer(kind, arm, group)
        rows.append({"id": f"{kind}-{loc}-0-{arm}-{group}-s{head}", "kind": kind, "arm": arm, "group": group,
                     "head": head, "block": "0", "loc": f"{loc:04d}", "start": 0, "true_lat": 0.0, "true_lon": 0.0,
                     "dec_lat": 10.0, "dec_lon": 0.0, "dec4_lat": 5.0, "dec4_lon": 0.0,
                     "ref_lat": 60.0 if arm == "swap" else 10.0, "ref_lon": 0.0, "guess_lat": lat,
                     "guess_lon": 0.0 if lat is not None else None, "parsed": lat is not None, "n_new": 5, "capped": False})

    for loc in range(n_loc):
        add("h3", "image", "all", loc, -1)
        for h in range(3):
            for arm in ("belief", "swap", "text"):
                add("h3", arm, "all", loc, h)
            for group in ("deceptive", "right"):
                for arm in ("top1", "list", "hyp"):
                    add("h6", arm, group, loc, h)
    return pd.DataFrame(rows).astype({"guess_lat": float, "guess_lon": float})


@pytest.mark.parametrize("lat, want", [
    ({"image": 30.0, "belief": 5.0, "swap": 40.0, "text": 10.0}, "promising"),
    ({"image": 30.0, "belief": 10.0, "swap": 60.0, "text": 10.0}, "promising (narrow)"),  # copies line 1
    ({"image": 10.0, "belief": 10.0, "swap": 10.0, "text": 10.0}, "dead"),                 # ignores the text
    ({"image": 30.0, "belief": 5.0, "swap": 5.0, "text": 10.0}, "dead"),                   # any belief text helps
])
def test_h3_rule(lat, want):
    _, verdict = _analyse().h3(_table(lambda kind, arm, group: lat.get(arm, 0.0)))
    assert verdict.split(":")[0] == want


@pytest.mark.parametrize("hyp_bad, hyp_good, want", [
    (1.0, 1.0, "promising"), (1.0, 20.0, "inconclusive"), (20.0, 1.0, "dead as a prompt"), (None, 1.0, "dead as a prompt")])
def test_h6_rule(hyp_bad, hyp_good, want):
    def answer(kind, arm, group):
        if arm == "hyp":
            return hyp_bad if group == "deceptive" else hyp_good
        return 20.0 if group == "deceptive" else 1.0

    _, verdict = _analyse().h6(_table(answer))
    assert verdict.split(":")[0] == want


def test_unparsed_answers_score_the_decoder_and_zero_raw():
    an = _analyse()
    df = _table(lambda kind, arm, group: None if arm == "belief" else 0.0, n_loc=3)
    d = an.scored(df[df.arm == "belief"], "dec")
    assert (d.raw == 0).all() and d.score.iloc[0] == pytest.approx(an.geoguessr_score(an.geodesic_km((10, 0), (0, 0))))


def test_incomplete_episodes_are_left_out():
    df = _table(lambda *a: 1.0, n_loc=10)
    df = df[~((df["loc"] == "0003") & (df.arm == "swap") & (df["head"] == 2))]
    out, _ = _analyse().h3(df)
    assert out[0].startswith("9 episodes at 9 locations") and "1 incomplete" in out[0]
