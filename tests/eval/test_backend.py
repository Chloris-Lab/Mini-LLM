import math
from types import SimpleNamespace

import numpy as np
import pytest

from petal.eval.backend import ScoringLM, log_softmax


def request(*args):
    return SimpleNamespace(args=args)


PAIRS = [
    ("The sky is", " blue."),
    ("A man mixes flour", " and water."),
    ("", "Hello world."),
    ("Trailing space ", "here."),
    ("She opened the jar", " by tapping the lid."),
]


def encode_pair(tokenizer, context, continuation):
    if context == "":
        cont_enc = tokenizer.encode(continuation).ids
        eos = tokenizer.token_to_id("<eos>")
        if eos != cont_enc[0]:
            return [eos], cont_enc
        return cont_enc[:1], cont_enc[1:]
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = tokenizer.encode(context + continuation).ids
    ctx_enc = tokenizer.encode(context).ids
    return ctx_enc, whole[len(ctx_enc) :]


@pytest.fixture
def lm(tokenizer):
    vocab = tokenizer.get_vocab_size()

    def logits_fn(seqs, tails):
        return [np.zeros((t, vocab)) for t in tails]

    return ScoringLM(tokenizer, logits_fn, max_length=64, batch_size=4, name="fake")


def test_loglikelihood_matches_hand_computation(lm, tokenizer):
    got = lm.loglikelihood([request(c, k) for c, k in PAIRS], disable_tqdm=True)
    vocab = tokenizer.get_vocab_size()
    for (context, continuation), (logprob, _) in zip(PAIRS, got):
        ctx_enc, cont_enc = encode_pair(tokenizer, context, continuation)
        assert len(ctx_enc) > 0 and len(continuation) > 0
        assert len(cont_enc) <= lm.max_length
        assert logprob == pytest.approx(-len(cont_enc) * math.log(vocab))


def test_log_softmax_is_normalized():
    x = np.array([[1.0, 2.0, 3.0], [-1000.0, 0.0, 1000.0]])
    logp = log_softmax(x)
    assert np.allclose(np.exp(logp).sum(axis=-1), 1.0)


def test_batching_does_not_change_scores(lm):
    reqs = [request(c, k) for c, k in PAIRS]
    lm.batch_size = 1
    single = lm.loglikelihood(reqs, disable_tqdm=True)
    lm.batch_size = 8
    batched = lm.loglikelihood(reqs, disable_tqdm=True)
    assert max(abs(a[0] - b[0]) for a, b in zip(single, batched)) < 1e-9


def test_long_inputs_are_truncated_on_the_left(lm, tokenizer):
    context = "The sky is blue. " * 40
    continuation = " And then everything changed."
    (logprob, _) = lm.loglikelihood([request(context, continuation)], disable_tqdm=True)[0]
    _, cont_enc = encode_pair(tokenizer, context, continuation)
    assert len(tokenizer.encode(context).ids + cont_enc) > lm.max_length + 1
    assert logprob == pytest.approx(-len(cont_enc) * math.log(tokenizer.get_vocab_size()))


def test_rolling_and_generation_run(lm):
    (score,) = lm.loglikelihood_rolling([request("The sky is blue.")], disable_tqdm=True)
    assert np.isfinite(score)
    out = lm.generate_until([request("The sky is", {"max_gen_toks": 5})], disable_tqdm=True)
    assert isinstance(out[0], str)


def test_registry_loads_expected_models():
    from pathlib import Path

    from petal.eval.registry import load_registry, load_suite, native_paths

    registry = load_registry()
    assert "pythia-70m-step143000" in registry
    assert "pythia-160m-step143000" in registry
    smol = registry["SmolLM2-135M"]
    assert smol.kind == "hf"
    assert smol.pretrained == "HuggingFaceTB/SmolLM2-135M"
    assert smol.revision == "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
    assert smol.params == 134_515_008
    assert smol.non_embedding_params == 134_515_008 - 49_152 * 576
    assert smol.max_length is None
    gemma = registry["gemma-3-270m"]
    assert gemma.kind == "hf"
    assert gemma.pretrained == "google/gemma-3-270m"
    assert gemma.revision == "9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1"
    assert gemma.params == 268_098_176
    assert gemma.non_embedding_params == 100_326_016
    assert gemma.max_length == 8192
    gpt2 = registry["gpt2-small"]
    assert gpt2.kind == "hf"
    assert gpt2.pretrained == "openai-community/gpt2"
    assert gpt2.revision == "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    assert gpt2.params == 124_337_664
    assert gpt2.non_embedding_params == 84_953_088
    assert all(m.pretrained and m.revision for m in registry.values() if m.kind == "hf")
    natives = [m for m in registry.values() if m.kind == "native"]
    assert natives, "no native models registered"
    local = registry["petal-1-150M-local"]
    assert local.sha256 is None
    for m in natives:
        assert m.tokenizer_sha256, f"{m.name} has no tokenizer fingerprint"
        if m.name != local.name:
            assert m.sha256, f"{m.name} has no checkpoint fingerprint"
    petal = registry["petal-1-150M"]
    assert petal.public is True
    assert petal.params == 152_596_224
    assert petal.non_embedding_params == 127_430_400
    assert petal.tokenizer == "digit32k/tok.json"
    checkpoint, tokenizer = native_paths(petal, base=Path("/data"))
    assert checkpoint == Path("/data/digit32k/150M/petal-1-150M.pt")
    assert tokenizer == Path("/data/digit32k/tok.json")
    suite = load_suite("small_lm")
    assert suite.batch_size == 4
    assert {t.name for t in suite.tasks} >= {"hellaswag", "arc_easy", "piqa"}
    with pytest.raises(SystemExit):
        load_suite("does_not_exist")


def test_unknown_tokens_are_shown_and_colored():
    from petal.eval.registry import Model, load_suite
    from petal.eval.report import markdown_table, model_colors

    suite = load_suite("smoke")
    unknown = Model(
        name="gpt2-small",
        kind="hf",
        family="gpt2-small",
        params=124_337_664,
        non_embedding_params=84_953_088,
        tokens_seen=None,
        pretrained="openai-community/gpt2",
        revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
    )
    known = Model(
        name="known",
        kind="hf",
        family="ref",
        params=100,
        non_embedding_params=80,
        tokens_seen=1_000_000_000,
    )
    rows = [
        {"model": m, "date": "20260101-000000", "scores": {t.name: (0.5, 0.01) for t in suite.tasks}}
        for m in (unknown, known)
    ]
    table = markdown_table(suite, rows)
    assert "unknown" in table
    assert "gpt2-small" in table
    colors = model_colors(rows)
    assert colors["gpt2-small"] == "#34d399"
    assert colors[unknown.name] != colors[known.name]


def test_hf_target_includes_max_length():
    from petal.eval.registry import Model
    from petal.eval.runner import build_target

    model = Model(
        name="hf",
        kind="hf",
        family="hf",
        params=1,
        non_embedding_params=1,
        tokens_seen=1,
        pretrained="org/model",
        revision="abc",
    )
    target, fingerprints = build_target(model, "cpu", 16, False)
    assert target["model"] == "hf"
    assert target["model_args"] == "pretrained=org/model,revision=abc,dtype=float32"
    assert fingerprints == {}

    model.max_length = 2048
    target, _ = build_target(model, "cpu", 16, False)
    assert target["model_args"] == "pretrained=org/model,revision=abc,dtype=float32,max_length=2048"


def test_verify_native_refuses_unpinned(tmp_path):
    from petal.eval.registry import Model, fingerprint, verify_native

    model = Model(
        name="x",
        kind="native",
        family="f",
        params=1,
        non_embedding_params=1,
        tokens_seen=1,
        checkpoint="m.pt",
    )
    (tmp_path / "m.pt").write_bytes(b"ckpt")
    (tmp_path / "tok.json").write_bytes(b"tok")
    with pytest.raises(SystemExit):
        verify_native(model, base=tmp_path)
    fp = fingerprint(model, base=tmp_path)
    model.sha256 = fp["sha256"]
    model.tokenizer_sha256 = fp["tokenizer_sha256"]
    _, found = verify_native(model, base=tmp_path)
    assert found == fp


def test_save_run_collect_and_report(tmp_path):
    import json

    from petal.eval.registry import Model, load_suite
    from petal.eval.report import collect, consistency_warnings, markdown_table
    from petal.eval.runner import save_run

    model = Model(
        name="fake",
        kind="native",
        family="fake",
        params=100,
        non_embedding_params=80,
        tokens_seen=1000,
        checkpoint="m.pt",
    )
    suite = load_suite("smoke")
    results = {
        "results": {
            t.name: {f"{t.primary},none": 0.5, f"{t.primary}_stderr,none": 0.01} for t in suite.tasks
        },
        "n-samples": {},
        "samples": {t.name: [] for t in suite.tasks},
    }
    meta = {
        "protocol": 1,
        "model": {"name": "fake"},
        "suite": {"num_fewshot": 0, "limit": 50},
        "device": "cpu",
        "lm_eval": "0.4.13",
        "mini_eval": {"commit": "abc", "dirty": False},
    }
    run_dir = tmp_path / "fake" / "smoke" / "20240101-000000"
    save_run(run_dir, dict(results), dict(meta))
    rows = collect(suite, {"fake": model}, results_dir=tmp_path)
    assert len(rows) == 1
    table = markdown_table(suite, rows)
    assert "fake" in table and "0.500" in table
    warnings = consistency_warnings(rows)
    assert any("limit" in w for w in warnings), warnings
    got = json.loads((run_dir / "results.json").read_text())
    assert "arc_easy" in got["results"]


def test_consistency_warnings_accepts_legacy_meta_key():
    from petal.eval.report import consistency_warnings

    base = {
        "lm_eval": "0.4.13",
        "protocol": 1,
        "suite": {"num_fewshot": 0, "limit": None},
        "device": "cpu",
    }
    new = {"meta": {**base, "mini_eval": {"commit": "abc", "dirty": False}}}
    legacy = {"meta": {**base, "mini_llm_eval": {"commit": "abc", "dirty": True}}}
    assert consistency_warnings([new]) == []
    assert any("working tree" in w for w in consistency_warnings([legacy]))
    unpinned = {"meta": {**base, "mini_eval": {"commit": "abc", "dirty": False}, "allow_unpinned": True}}
    assert any("provisional" in w for w in consistency_warnings([unpinned]))


def test_build_report_always_writes_markdown_and_plots(tmp_path):
    from petal.eval.registry import Model, load_suite
    from petal.eval.report import build_report
    from petal.eval.runner import save_run

    models = {
        "fake-a": Model(
            name="fake-a",
            kind="native",
            family="fake",
            params=100,
            non_embedding_params=80,
            tokens_seen=1000,
            checkpoint="m.pt",
        ),
        "fake-b": Model(
            name="fake-b",
            kind="native",
            family="fake",
            params=200,
            non_embedding_params=160,
            tokens_seen=2000,
            checkpoint="m.pt",
        ),
        "petal-1-150M-base": Model(
            name="petal-1-150M-base",
            kind="native",
            family="petal-1",
            group="mini",
            public=True,
            params=300,
            non_embedding_params=240,
            tokens_seen=3000,
            checkpoint="m.pt",
        ),
    }
    suite = load_suite("smoke")
    for i, name in enumerate(models):
        results = {
            "results": {
                t.name: {f"{t.primary},none": 0.5 + 0.05 * i, f"{t.primary}_stderr,none": 0.01}
                for t in suite.tasks
            },
            "n-samples": {},
            "samples": {t.name: [] for t in suite.tasks},
        }
        meta = {
            "protocol": 1,
            "model": {"name": name},
            "suite": {"num_fewshot": 0, "limit": None},
            "device": "cpu",
            "lm_eval": "0.4.13",
            "mini_eval": {"commit": "abc", "dirty": False},
        }
        save_run(tmp_path / "results" / name / "smoke" / f"20240101-00000{i}", dict(results), dict(meta))
    out = build_report(
        "smoke", results_dir=tmp_path / "results", reports_dir=tmp_path / "reports", registry=models
    )
    text = out.read_text()
    assert "fake-a" in text and "fake-b" in text
    note = "The assistant is evaluated in base format, not a verdict of chat quality."
    for view in ("private", "public"):
        for variant in ("with_base", "without_base"):
            directory = tmp_path / "reports" / view / variant
            report = directory / f"smoke_{view}.md"
            assert report.exists()
            content = report.read_text()
            for png in ("vs_tokens", "vs_params"):
                assert (directory / f"smoke_{view}_{png}.png").exists()
                assert f"smoke_{view}_{png}.png" in content
            assert ("petal-1-150M-base" in content) == (variant == "with_base")
            assert (note in content) == (variant == "with_base")
    assert not (tmp_path / "reports" / "smoke_private.html").exists()
    assert not (tmp_path / "reports" / "history").exists()
