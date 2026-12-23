"""GLM summary-concat checks with the binary cache and simulated chunked prefill."""
from types import SimpleNamespace
import json

import httpx
import numpy as np
import pytest

from remory import MemoryStore
from remory.glm_engine import GlmRemory
from remory.types import GLM_CONCAT, is_glm


def test_glm_summary_geometry_and_padding():
    torch = pytest.importorskip("torch")
    from remory.models.glm_summary_concat import Geometry, SummaryMemory
    c = Geometry(width=16, heads=2, kv_heads=1, dim=8, intermediate=32, layers=2,
                 conv_group=4)
    model = SummaryMemory(c)
    for n in (1, 8, 9):
        x, h = torch.randn(1, n, 16), torch.randn(1, 19, 16)
        y = model(x, h)
        assert y.shape == x.shape and torch.isfinite(y).all()
        assert not torch.equal(y, model(x, h + 1))
        assert not torch.equal(y, model(x + 1, h))


def test_glm_summary_transport_and_recursive_scatter(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from remory.backends import glm_hook
    from remory.backends.glm_http import GlmSGLangHTTPBackend
    from remory.models import load
    from remory.backends.sglang_worker import engine_settings

    cfg = dict(schema=GLM_CONCAT, target_revision="test", source_global_step=1,
               feature_view="final_causal_hidden_states", compressor=dict(target_hidden_size=4096),
               token_contract=dict(max_summary_tokens=20, end_token_id=99,
                                   student_summary_before_ids=[12], student_summary_after_ids=[]))
    assert is_glm(cfg)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "manifest.json").write_text(json.dumps(dict(safetensors_sha256="a" * 64)))
    monkeypatch.setenv("GLM53_COMPRESSOR_CHECKPOINT", str(tmp_path))
    monkeypatch.setenv("GLM53_MEMORY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(glm_hook, "_LIVE_ADAPTER", None)
    observed = []

    def memory(q, h):
        observed.append((q.clone(), h.clone()))
        return q + h[:, :1]

    monkeypatch.setattr(load, "load_compressor", lambda *args, **kwargs: (memory, cfg))
    table = torch.nn.Embedding(100, 4096, dtype=torch.bfloat16)
    with torch.no_grad():
        table.weight.copy_(torch.arange(100)[:, None])
    logits = torch.nn.Module()
    logits.forward = lambda ids, states: states
    model = SimpleNamespace(model=SimpleNamespace(embed_tokens=table), logits_processor=logits)
    adapter = glm_hook.Glm53MemoryAdapter(model)
    settings = engine_settings(dict(actor="test", model_family="glm", gpu=0, context_limit=4096,
        memory_fraction=.8, checkpoint=str(tmp_path), weights_sha256="a" * 64, summary_concat=True))
    logits.register_forward_hook(glm_hook.make_attestation_hook(settings["forward_hooks"][0]["config"]))
    prompts = []

    def send(request):
        body = json.loads(request.content)
        glm_hook.validate_http_request(SimpleNamespace(**body))
        params = body["sampling_params"]["custom_params"]
        ids = body["input_ids"]
        prompts.append(ids)
        with torch.inference_mode():
            for left in range(0, len(ids), 3):
                tokens = torch.tensor(ids[left:left + 3])
                batch = SimpleNamespace(forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
                    sampling_info=SimpleNamespace(custom_params=[params]),
                    extend_seq_lens_cpu=[len(tokens)], extend_prefix_lens_cpu=[left])
                adapter.begin(batch)
                logits(tokens, table(tokens) + 1)
                adapter.finish()
        return httpx.Response(200, json={"output_ids": [5], "text": "ok", "meta_info": {"finish_reason": "stop"}})

    backend = GlmSGLangHTTPBackend("http://test", cfg, tmp_path, context_limit=4096,
        cache_dir=adapter.root, weights_sha256="a" * 64, transport=httpx.MockTransport(send))
    try:
        engine = GlmRemory(backend, MemoryStore(tmp_path / "memory.sqlite"))
        args = dict(owner="first", prefix_ids=[1, 2, 3, 4])
        first = engine.compact(**args, history_ids=[7, 8, 9], summary_ids=[11, 12])
        np.testing.assert_array_equal(first.embeddings[:, 0], [20, 21])
        assert prompts == [[1, 2, 3, 4, 12, 11, 12], [1, 2, 3, 4, 7, 8, 9]]
        second = engine.compact(**args, history_ids=[13], previous=first.handle, summary_ids=[21])
        assert observed[1][1][0, :, 0].tolist() == [13, 12, 13, 21, 22, 14]
        assert engine.generate(owner="first", handle=second.handle, continuation_ids=[23],
                               max_new_tokens=1).text == "ok"
        assert prompts[-1] == [1, 2, 3, 4, 12, 21, 99, 23]
        assert not adapter.encodes and not adapter.recovers
        with pytest.raises(ValueError, match="complete prefix"):
            backend.encode(engine._prepare(owner="first", handle=second.handle),
                           start=2, end=7, operation="leaves")
    finally:
        backend.close()


def test_glm_writer_reserves_residual_space_and_strips_thinking(tmp_path):
    from remory.adapters.harness import GlmChatTemplate
    from remory.codex.provider import Provider
    cfg = dict(schema=GLM_CONCAT, token_contract=dict(max_summary_tokens=8192,
               student_summary_before_ids=[12, 13], student_summary_after_ids=[]))
    info = dict(config=cfg, context_limit=6010, identity="test")
    provider = Provider("http://localhost", info, None, tmp_path, session_id="test", max_new_tokens=4000)
    codec = GlmChatTemplate(SimpleNamespace(encode=lambda text, **kw: [7] if text == "done" else [8]))
    codec.split = lambda p, m, **kw: ([1], [2, 3])
    calls = []

    def generate(**params):
        assert params["max_new_tokens"] == 1003
        assert "json_schema" not in params["sampling"]
        return dict(meta_info={"finish_reason": "stop"}, text="private</think>done<|user|>")

    def compact(**params):
        calls.append(params)
        return dict(handle="h", receipt={"memory_tokens": 4})

    client = SimpleNamespace(generate=generate, compact=compact)
    messages = [{"role": "assistant", "content": "visible"}]
    checkpoint, _ = provider._compact(codec, [], messages, None, [], client)
    assert checkpoint["summary"] == "done"
    assert calls[0]["summary_ids"] == [7]
    client.generate = lambda **kw: dict(meta_info={"finish_reason": "stop"}, text="unfinished")
    with pytest.raises(RuntimeError, match="did not finish"):
        provider._compact(codec, [], messages, None, [], client)
    assert len(calls) == 1


def test_glm_old_and_new_ids_resolve_to_one_pinned_revision(tmp_path, monkeypatch):
    import hashlib
    hub = pytest.importorskip("huggingface_hub")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from remory.models.load import GLM_ALIAS, GLM_REVISION, GLM_WEIGHTS, resolve_checkpoint
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "manifest.json").write_text(json.dumps({"config_sha256": hashlib.sha256(b"{}").hexdigest()}))
    requests = []

    def local(repo, revision, allow_patterns):
        requests.append((repo, revision))
        return tmp_path

    monkeypatch.setattr(hub, "snapshot_download", local)
    assert len(GLM_REVISION) == 40
    resolve_checkpoint(GLM_WEIGHTS)
    resolve_checkpoint(GLM_ALIAS)
    resolve_checkpoint(GLM_ALIAS, revision="legacy")
    assert requests == [(GLM_WEIGHTS, GLM_REVISION)] * 2 + [(GLM_WEIGHTS, "legacy")]
