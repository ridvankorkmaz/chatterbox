from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from chatterbox.models.s3gen.s3gen import S3Token2Mel, S3GEN_SR
from chatterbox.models.t3.llama_configs import LLAMA_CONFIGS
from chatterbox.models.t3.modules.cond_enc import T3Cond
from chatterbox.models.t3.modules.t3_config import T3Config
from chatterbox.models.t3.t3 import T3


@pytest.fixture
def turbo():
    return False


@pytest.fixture
def model(monkeypatch, turbo):
    monkeypatch.setitem(LLAMA_CONFIGS, "tiny", dict(
        vocab_size=8, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
    ))
    hp = T3Config()
    hp.llama_config_name = "tiny"
    hp.use_perceiver_resampler = False
    if turbo:
        monkeypatch.setitem(LLAMA_CONFIGS, "tiny", dict(
            model_type="gpt2", vocab_size=8, hidden_size=16, n_embd=16,
            n_layer=1, n_head=2, n_positions=64,
        ))
        hp.input_pos_emb = None
        hp.speech_tokens_dict_size = 6563
        hp.emotion_adv = False
    return T3(hp).eval()


def decode(model, monkeypatch, steps, *, turbo=False, cfg=0.5, temperature=1.0):
    # Run the transformer and cache normally, controlling only the output scores.
    scores = iter(steps)

    def project(hidden):
        logits = hidden.new_full((*hidden.shape[:2], model.hp.speech_tokens_dict_size), -100.)
        for token, score in next(scores).items():
            logits[:, -1, token] = score
        return logits

    monkeypatch.setattr(model.speech_head, "forward", project)
    cond = T3Cond(speaker_emb=torch.zeros(1, 256), emotion_adv=torch.zeros(1, 1, 1))
    text = torch.tensor([[255, 42, 0]])
    if turbo:
        return model.inference_turbo(cond, text, temperature=temperature, max_gen_len=3).tolist()
    return model.inference(t3_cond=cond, text_tokens=text.repeat(2 if cfg else 1, 1),
                           cfg_weight=cfg, temperature=temperature, max_new_tokens=3).tolist()


def test_guidance_disabled(model, monkeypatch):
    assert decode(model, monkeypatch, [{7: 1}, {6562: 1}], cfg=0) == [[7, 6562]]


@pytest.mark.parametrize("turbo", [False, True])
def test_zero_temperature_is_greedy(model, monkeypatch, turbo):
    def unexpected_sample(*args, **kwargs):
        pytest.fail("zero temperature must not sample")
    monkeypatch.setattr(torch, "multinomial", unexpected_sample)
    result = decode(model, monkeypatch, [{4: 1, 5: 2}, {6562: 1}], turbo=turbo, temperature=0)
    assert result == ([[5]] if turbo else [[5, 6562]])


def test_reserved_ids_never_reach_decoder(model, monkeypatch):
    steps = [{7: 1}, {8193: 100, 6561: 50, 8: 1}, {6562: 1}]
    assert decode(model, monkeypatch, steps) == [[7, 8, 6562]]


@pytest.mark.parametrize("turbo", [False, True])
def test_no_eos_before_speech(model, monkeypatch, turbo):
    result = decode(model, monkeypatch, [{6562: 100, 7: 1}, {6562: 1}], turbo=turbo)
    assert result == ([[7]] if turbo else [[7, 6562]])


@pytest.mark.parametrize("frames,tokens", [(7, 4), (8, 3), (6, 3)])
def test_prompt_uses_complete_token_frame_pairs(frames, tokens):
    encoder = SimpleNamespace(
        device=torch.device("cpu"), dtype=torch.float32,
        mel_extractor=Mock(return_value=torch.zeros(1, 80, frames)),
        speaker_encoder=Mock(inference=Mock(return_value=torch.zeros(1, 192))),
        tokenizer=Mock(return_value=(torch.arange(tokens)[None], torch.tensor([tokens]))),
    )
    ref = S3Token2Mel.embed_ref(encoder, torch.zeros(4800), S3GEN_SR)
    assert ref["prompt_token"].shape == (1, 3)
    assert ref["prompt_token_len"].item() == 3
    assert ref["prompt_feat"].shape == (1, 6, 80)


def test_unbatched_guidance_with_default_limit(model, monkeypatch):
    model.hp.max_speech_tokens = 2
    cond = T3Cond(speaker_emb=torch.zeros(1, 256), emotion_adv=torch.zeros(1, 1, 1))

    def project(hidden):
        assert hidden.size(0) == 2
        logits = hidden.new_zeros((*hidden.shape[:2], model.hp.speech_tokens_dict_size))
        logits[0, -1, 7] = 2
        logits[1, -1, 7] = 10
        logits[0, -1, 8] = 1
        return logits

    monkeypatch.setattr(model.speech_head, "forward", project)
    result = model.inference(t3_cond=cond, text_tokens=torch.tensor([255, 42, 0]), do_sample=False)
    assert result.tolist() == [[8, 8]]


def test_mlx_requires_mps(model):
    with pytest.raises(ValueError, match="MPS"):
        model.enable_mlx()
    assert model._mlx_decoder is None


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple silicon")
@pytest.mark.parametrize("batch", [1, 2])
@torch.inference_mode()
def test_mlx_matches_torch_with_cached_tokens(model, batch):
    pytest.importorskip("mlx.core")
    model.to("mps")
    model.enable_mlx()
    # Cross the 256-position cache allocation boundary for the guided case.
    prompt = torch.randn(batch, 255 if batch == 2 else 7, model.dim, device="mps")
    session = model._mlx_decoder.start(prompt)
    # Compare successive cached predictions against a full PyTorch forward.
    embeds = prompt
    for position in range(4):
        if position:
            token = torch.tensor([[position + 20]])
            session.step(token, position)
            x = model.speech_emb(token.to("mps")) + model.speech_pos_emb.get_fixed_embedding(position)
            embeds = torch.cat([embeds, x.expand(batch, -1, -1)], dim=1)
        hidden = model.tfmr(inputs_embeds=embeds, use_cache=False).last_hidden_state
        expected = model.speech_head(hidden[:, -1]).cpu()
        torch.testing.assert_close(session.logits, expected, atol=0.01, rtol=0.01)
    # A new request must not inherit the previous cache.
    torch.testing.assert_close(model._mlx_decoder.start(prompt).logits,
                               model.speech_head(model.tfmr(inputs_embeds=prompt).last_hidden_state[:, -1]).cpu(),
                               atol=0.01, rtol=0.01)
    model.enable_mlx(False)
    assert model._mlx_decoder is None


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple silicon")
@pytest.mark.parametrize("temperature", [0, 0.8])
def test_mlx_sampling_controls_and_eos(model, temperature):
    mx = pytest.importorskip("mlx.core")
    from chatterbox.models.t3.inference.mlx_backend import MLXSession

    session = MLXSession.__new__(MLXSession)

    def set_scores(step):
        scores = torch.full((2, 8194), -100.0)
        scores[:, 8193] = 500.0
        scores[:, 6561] = 500.0
        scores[:, 6562] = 200.0 if step != 1 else -100.0
        scores[0, 4], scores[1, 4] = 95.0, 150.0
        scores[:, 7], scores[:, 8] = 90.0, 80.0
        session.scores = mx.array(scores.numpy())

    set_scores(0)
    session.step = lambda token, position: set_scores(position)
    # Guidance suppresses 4, then repetition penalty moves 7 below 8.
    result = session.generate(model.hp, 5, 0.5, 1.2, temperature, 0.05)
    assert result.tolist() == [[7, 8, 6562]]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple silicon")
@pytest.mark.parametrize("cfg", [0, 0.5])
@torch.inference_mode()
def test_mlx_left_padded_prompts_match_individual_logits(model, cfg):
    mx = pytest.importorskip("mlx.core")
    model.to("mps").enable_mlx()
    decoder = model._mlx_decoder
    cond = T3Cond(speaker_emb=torch.zeros(1, 256), emotion_adv=torch.zeros(1, 1, 1)).to(device="mps")
    texts = [torch.tensor([[255, 42, 0]]), torch.tensor([[255, 39, 38, 22, 0]])]
    batch = decoder.prompt(model.prepare_conditioning(cond), texts, cfg)
    branches = 2 if cfg else 1
    singles = []
    for text in texts:
        bos = torch.full((branches, 1), model.hp.start_speech_token, device="mps")
        prompt, _ = model.prepare_input_embeds(
            t3_cond=cond, text_tokens=text.to("mps").expand(branches, -1),
            speech_tokens=bos, cfg_weight=cfg,
        )
        singles.append(decoder.start(torch.cat([prompt, prompt[:, -1:]], dim=1)))
    for step in range(3):
        expected = torch.cat([s.logits for s in singles])
        torch.testing.assert_close(batch.logits, expected, atol=0.005, rtol=0.005)
        tokens = [4 + step, 11 + step]
        batch.step(mx.repeat(mx.array(tokens), branches), step + 1)
        for session, token in zip(singles, tokens):
            session.step(token, step + 1)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple silicon")
def test_mlx_batch_stops_each_row_at_its_own_eos(model):
    mx = pytest.importorskip("mlx.core")
    from chatterbox.models.t3.inference.mlx_backend import MLXSession

    session = MLXSession.__new__(MLXSession)

    def step(token, position):
        scores = torch.full((4, 8194), -100.)
        scores[:2, [4, 6562, 5][position]] = 100
        scores[2:, [7, 8, 6562][position]] = 100
        session.scores = mx.array(scores.numpy())

    session.step = step
    step(None, 0)
    rows = session.generate_many(model.hp, 3, 0.5, 1.2, 0, 0.05)
    assert [row.tolist() for row in rows] == [[4, 6562], [7, 8, 6562]]
