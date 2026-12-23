"""CPU checks for the released summary-conditioned writeback path."""
from types import SimpleNamespace

import numpy as np
import pytest

from remory import Contract, MemoryStore, Remory


def config(width=4):
    return dict(schema="remory_summary_concat_v1", compressor=dict(target_hidden_size=width),
                summary_contract=dict(student_summary_before_ids=[10], student_summary_after_ids=[11],
                                      end_token_id=99, max_summary_tokens=8))


def test_writeback_restores_one_envelope_and_all_previous_rows(runtime):
    backend = runtime.backend
    backend.contract = runtime.contract = Contract.from_config(config(3), identity="test")
    calls = []

    def encode(source, *, operation, start, end, summary=None):
        calls.append((operation, source, start, end))
        if operation == "summary":
            return np.ones((end - start, 3), dtype=np.float32)
        assert operation == "writeback" and end == len(source.input_ids)
        return summary * len(calls)

    backend.encode = encode
    args = dict(owner="a", prefix_ids=[1, 2], history_ids=[3, 4, 5])
    first = runtime.compact(**args, summary_ids=[50, 51])
    assert calls[0][1].input_ids == (1, 2, 10, 50, 51)
    assert calls[1][1].input_ids == (1, 2, 3, 4, 5)
    assert first.receipt["memory_tokens"] == 6
    child = runtime.compact(**args, summary_ids=[56])
    second = runtime.compact(**args, summary_ids=[52], previous=first.handle, branches=[child.handle])
    old = calls[-1][1]
    assert old.input_ids == (1, 2, 10, 50, 51, 99, 99, 11, 3, 4, 5, 10, 56, 99, 11)
    assert old.memory_positions == (5, 6, 13)
    np.testing.assert_array_equal(old.memory, np.concatenate([first.embeddings, child.embeddings]))
    assert second.receipt["soft_tokens"] == 1
    assert second.receipt["source_memory_slots"] == 3
    restored = runtime._prepare(owner="a", handle=second.handle, continuation_ids=[60])
    assert restored.input_ids == (1, 2, 10, 52, 99, 11, 60)
    with pytest.raises(ValueError, match="exceeds checkpoint"):
        runtime.compact(**args, summary_ids=[8] * 9)
    with pytest.raises(ValueError, match="prefix"):
        runtime.compact(**dict(args, prefix_ids=[2]), summary_ids=[7], previous=first.handle)


def tiny(width=4):
    from remory.models.summary_concat import DeepWriteback, SummaryWriteback
    return DeepWriteback(SummaryWriteback(width, 2, query_chunk_size=2), width * 2, 2, 2)


def test_hook_receives_last_states_and_excludes_prefix():
    torch = pytest.importorskip("torch")
    from remory.backends.sglang_hook import ResidualHook, validate_payload
    hook = ResidualHook({"checkpoint": "unit"})
    hook.compressor = tiny().eval()
    states, queries = torch.randn(9, 4), torch.randn(3, 4)
    hook.payload = dict(mode="encode", operation="writeback", start=2, end=9,
                        positions=[3], memory=[[0.] * 4], summary=queries.tolist())
    validate_payload(hook.payload, 9, 4, block=1, max_depth=1)
    result = hook(None, (None, states), SimpleNamespace())
    assert result.remory_packed_hidden_states
    torch.testing.assert_close(result.hidden_states, hook.compressor(queries[None], states[None, 2:])[0])
    with pytest.raises(ValueError):
        validate_payload(dict(hook.payload, positions=[1]), 9, 4, block=1, max_depth=1)


def test_full_forward_kl_and_frozen_reader():
    torch = pytest.importorskip("torch")
    from remory.online.writeback import WritebackObjective
    torch.manual_seed(9)
    table = torch.nn.Embedding(100, 4).requires_grad_(False)
    head = torch.nn.Linear(4, 17).requires_grad_(False)
    target = SimpleNamespace(model=table, lm_head=head, embed_ids=lambda ids: table(torch.tensor([ids])),
                             student_hidden=lambda x, grad: x.cumsum(1))
    model = tiny()
    event = SimpleNamespace(prefix_ids=(1,), history_ids=(2, 99, 3), opening_ids=(4,),
                            target_ids=(5, 6, 7), source_memory=torch.randn(1, 4),
                            source_memory_positions=(2,))
    obj = WritebackObjective(target, model, config()["summary_contract"], projection_tokens=2)
    stats = obj.backward_response(event, {"ids": [8, 9]})
    assert stats["tokens"] == 3 and table.training
    assert all(p.grad is None for p in [*head.parameters(), *table.parameters()])
    actual = model.first.v_proj.weight.grad.clone()
    assert actual.norm() > 0
    model.zero_grad()
    raw = target.embed_ids([1, 2, 99, 3, 4, 5, 6, 7])
    raw[:, [2]] = event.source_memory
    raw = raw.cumsum(1)
    left = target.embed_ids([1, 10, 8, 9])
    residual = model(left.cumsum(1)[:, -2:], raw[:, 1:4])
    compact = torch.cat([left, residual, target.embed_ids([11, 4, 5, 6, 7])], 1).cumsum(1)
    teacher = head(raw[:, 4:7]).log_softmax(-1)
    # The opening token at position 7 predicts the first action token.
    student = head(compact[:, 7:10]).log_softmax(-1)
    expected = (teacher.exp() * (teacher - student)).sum()
    expected.backward()
    assert stats["loss_sum"] == pytest.approx(expected.item(), abs=1e-5)
    torch.testing.assert_close(actual, model.first.v_proj.weight.grad)


def test_tiny_reader_recursive_generation(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from remory.backends.transformers import TransformersBackend
    actor = Qwen3ForCausalLM(Qwen3Config(vocab_size=100, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        max_position_embeddings=128, attention_dropout=0.0))
    backend = TransformersBackend(actor, tiny(16), SimpleNamespace(decode=lambda *a, **kw: "ok"),
                                  Contract.from_config(config(16), identity="test"))
    engine = Remory(backend, MemoryStore(tmp_path / "test.sqlite"))
    args = dict(owner="a", prefix_ids=[1], history_ids=[2, 3, 4, 5])
    first = engine.compact(**args, summary_ids=[20, 21])
    second = engine.compact(**args, summary_ids=[22], previous=first.handle)
    assert second.embeddings.shape == (1, 16)
    assert np.isfinite(second.embeddings).all()
    result = engine.generate(owner="a", handle=second.handle, continuation_ids=[60], max_new_tokens=2)
    assert 1 <= len(result.output_ids) <= 2


def test_writer_changes_only_summary_pass(tmp_path):
    import json
    from remory.codex import handoff
    from remory.codex.provider import Provider

    cfg = config()
    schema = {"type": "object", "required": ["current_progress"], "properties": {
        "current_progress": {"type": "array", "minItems": 1, "maxItems": 12, "items": {"type": "string"}}}}
    cfg["summary_contract"].update(max_summary_tokens=8192, prompt="original", output_schema=schema,
                                    generation_suffix_ids=[7])
    info = dict(config=cfg, context_limit=20000, identity="test")
    tokenizer = SimpleNamespace(decode=lambda *a, **kw: "<original>",
                                encode=lambda s, **kw: [8] if s == "<" + handoff.PROMPT + ">" else [9])
    provider = Provider("http://localhost", info, tokenizer, tmp_path, session_id="test", max_new_tokens=5000)
    messages = [{"role": "assistant", "content": "visible", "reasoning_content": "private"}]
    codec = SimpleNamespace(split=lambda p, m: ([1], [2, 3] if "reasoning_content" in m[0] else [2]),
                            summary=lambda text: [50, 51])
    calls = []

    def generate(**params):
        assert params["input_ids"] == [1, 2, 8]
        assert params["max_new_tokens"] == 4608
        assert json.loads(params["sampling"]["json_schema"])["properties"]["current_progress"]["maxItems"] == 6
        return dict(meta_info={"finish_reason": "stop"}, text='{"current_progress":["ok"]}')

    def compact(**params):
        calls.append(params)
        return dict(handle="h", receipt={"memory_tokens": 6})

    client = SimpleNamespace(generate=generate, compact=compact)
    provider._compact(codec, [], messages, None, [], client)
    assert calls[0]["history_ids"] == [2, 3]
    assert schema["properties"]["current_progress"]["maxItems"] == 12
    client.generate = lambda **kw: dict(meta_info={"finish_reason": "length"}, text="partial")
    with pytest.raises(RuntimeError, match="did not complete"):
        provider._compact(codec, [], messages, None, [], client)
    assert len(calls) == 1
