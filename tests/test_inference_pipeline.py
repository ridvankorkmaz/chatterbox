import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from chatterbox import mtl_tts, tts, tts_turbo
from chatterbox._generation import text_chunks
from chatterbox.models.t3.modules.cond_enc import T3Cond
from chatterbox.models.tokenizers import tokenizer


@pytest.fixture
def local_loader(tmp_path, monkeypatch):
    for name in ("VoiceEncoder", "T3", "S3Gen", "MTLTokenizer"):
        monkeypatch.setattr(mtl_tts, name, Mock())
    monkeypatch.setattr(mtl_tts.perth, "PerthImplicitWatermarker", Mock())
    monkeypatch.setattr(mtl_tts, "load_safetensors", Mock(return_value={}))
    monkeypatch.setattr(torch, "load", Mock(return_value={"t3": {"speaker_emb": torch.zeros(1)}, "gen": {}}))
    (tmp_path / "conds.pt").touch()
    (tmp_path / mtl_tts.MULTILINGUAL_T3_MODELS["v3"]).touch()
    return tmp_path


def test_local_checkpoint_selection(local_loader):
    load = mtl_tts.ChatterboxMultilingualTTS.from_local
    load(local_loader, "cpu")
    mtl_tts.load_safetensors.assert_called_with(local_loader / "t3_mtl23ls_v3.safetensors")
    with pytest.raises(FileNotFoundError, match="v2"):
        load(local_loader, "cpu", t3_model="v2")
    (local_loader / "t3_mtl23ls_v2.safetensors").touch()
    load(local_loader, "cpu")
    mtl_tts.load_safetensors.assert_called_with(local_loader / "t3_mtl23ls_v2.safetensors")
    load(local_loader, "cpu", t3_model="v3")
    mtl_tts.load_safetensors.assert_called_with(local_loader / "t3_mtl23ls_v3.safetensors")


@pytest.mark.parametrize("device", ["cpu", torch.device("cpu")])
def test_cuda_saved_tensors_are_remapped(local_loader, device):
    mtl_tts.ChatterboxMultilingualTTS.from_local(local_loader, device, t3_model="v3")
    assert {call.args[0].name for call in torch.load.call_args_list} == {"ve.pt", "s3gen.pt", "conds.pt"}
    for call in torch.load.call_args_list:
        assert torch.device(call.kwargs["map_location"]).type == "cpu"


def test_chinese_mapping_works_without_hub_cache(tmp_path, monkeypatch):
    (tmp_path / "Cangjie5_TC.json").write_text(json.dumps(["你\tonf"]))
    monkeypatch.setattr(tokenizer, "hf_hub_download", Mock())
    monkeypatch.setattr(tokenizer.ChineseCangjieConverter, "_init_segmenter", lambda self: None)
    convert = tokenizer.ChineseCangjieConverter(tmp_path)
    tokenizer.hf_hub_download.assert_not_called()
    assert convert("你") == "[cj_o][cj_n][cj_f][cj_.]"


@pytest.fixture(params=[tts.ChatterboxTTS, mtl_tts.ChatterboxMultilingualTTS, tts_turbo.ChatterboxTurboTTS])
def pipeline(request):
    cls = request.param
    model = cls.__new__(cls)
    model.device = "cpu"
    model.t3 = Mock(hp=SimpleNamespace(max_text_tokens=2048, start_text_token=255, stop_text_token=0))
    model.t3.inference.return_value = torch.tensor([[7, 8, 6562]])
    model.t3.inference_turbo.return_value = torch.tensor([[7, 8]])
    model.tokenizer = Mock(return_value=SimpleNamespace(input_ids=torch.tensor([[3]])))
    model.tokenizer.text_to_tokens.return_value = torch.tensor([[3]])
    model.s3gen = Mock()
    model.s3gen.inference.return_value = (torch.ones(1, 80), None)
    model.sr = 24000
    model.watermarker = Mock()
    model.watermarker.apply_watermark.side_effect = lambda wav, sample_rate: wav
    model.conds = voice(1)
    options = {"language_id": "tr"} if cls is mtl_tts.ChatterboxMultilingualTTS else {}
    return model, options


def voice(index):
    return mtl_tts.Conditionals(
        T3Cond(speaker_emb=torch.tensor([[float(index)]]), emotion_adv=torch.tensor([[[0.5]]])),
        {"embedding": torch.tensor([index])},
    )


def test_one_off_voice_does_not_replace_default(pipeline):
    model, options = pipeline
    original = model.conds
    model._build_conditionals = Mock(side_effect=lambda *args: voice(2))
    model.generate("Hello.", audio_prompt_path="prompt.wav", **options)
    assert model.conds is original
    model.generate("Again.", **options)
    model.prepare_conditionals("prompt.wav")
    model.generate("Again.", **options)
    refs = [call.kwargs["ref_dict"]["embedding"].item() for call in model.s3gen.inference.call_args_list]
    assert refs == [2, 1, 2]


def test_overlapping_requests_use_matching_voice_data(pipeline):
    model, options = pipeline
    original = model.conds

    def switch_voice(**kwargs):
        assert kwargs["t3_cond"].speaker_emb.item() == 1
        # Simulate another request changing the prepared voice mid-generation.
        model.conds = voice(2)
        return torch.tensor([[7, 8, 6562]])

    model.t3.inference.side_effect = model.t3.inference_turbo.side_effect = switch_voice
    model.generate("Hello.", **options)
    ref = model.s3gen.inference.call_args.kwargs["ref_dict"]
    assert ref["embedding"].item() == 1
    assert ref is not original.gen


def test_long_input_is_synthesized_in_order(pipeline):
    model, options = pipeline
    text = "Merhaba dünya! " * 170
    out = model.generate(text, **options)
    encode = model.tokenizer if isinstance(model, tts_turbo.ChatterboxTurboTTS) else model.tokenizer.text_to_tokens
    chunks = [call.args[0] for call in encode.call_args_list]
    assert len(chunks) > 1
    assert " ".join(chunks) == text.strip()
    if options:
        out, text_count, speech_count = out
        assert text_count == 3 * len(chunks)  # One text token plus start and stop
        assert speech_count == 2 * len(chunks)  # Excludes EOS
        assert all(call.kwargs["language_id"] == "tr" for call in encode.call_args_list)
    assert out.shape == (1, len(chunks) * 80)


def test_token_expansion_obeys_embedding_limit():
    def encode(text):
        return torch.tensor([[ord(c) for c in text for _ in range(5)]])

    text = "你好世界" * 30
    chunks = list(text_chunks(text, encode, max_tokens=49))
    assert all(0 < t.size(-1) <= 49 for t in chunks)
    assert torch.equal(torch.cat(chunks, dim=-1), encode(text))


def test_blank_input_stops_before_sampling():
    encode = Mock()
    with pytest.raises(ValueError, match="non-whitespace"):
        list(text_chunks("   \t\n", encode, max_tokens=2048))
    encode.assert_not_called()


def test_sentence_boundaries_take_priority_over_later_spaces():
    first = "First sentence."
    second = "word " * 58
    encode = Mock(return_value=torch.tensor([[1]]))
    list(text_chunks(first + " " + second, encode, max_tokens=2048))
    assert [call.args[0] for call in encode.call_args_list] == [first, second.strip()]


def test_one_off_exaggeration_preserves_prepared_conditioning():
    from chatterbox._generation import request_conditionals

    default = voice(1)
    current = request_conditionals(default, exaggeration=0.9)
    current.t3.cond_prompt_speech_emb = torch.ones(1)
    assert current.t3.emotion_adv.item() == pytest.approx(0.9)
    assert default.t3.emotion_adv.item() == 0.5
    assert default.t3.cond_prompt_speech_emb is None


def test_multilingual_batch_chunk_order_and_fallback():
    model = mtl_tts.ChatterboxMultilingualTTS.__new__(mtl_tts.ChatterboxMultilingualTTS)
    model.device = "cpu"
    model.conds = voice(1)
    model.t3 = Mock(mlx_enabled=True, hp=SimpleNamespace(
        max_text_tokens=2048, start_text_token=255, stop_text_token=0,
    ))
    model.tokenizer = Mock()
    model.tokenizer.text_to_tokens.return_value = torch.tensor([[42]])
    model.t3.inference_batch.return_value = [torch.tensor([7, 6562]), torch.tensor([8, 9, 6562])]
    model.t3.inference.return_value = torch.tensor([[10, 6562]])
    model.s3gen = Mock()
    model.s3gen.inference.side_effect = lambda speech_tokens, ref_dict: (
        torch.full((1, 3), speech_tokens[0].item()), None,
    )
    model.s3gen.inference_batch.side_effect = lambda sequences, ref_dict: [
        torch.full((1, 3), row[0].item()) for row in sequences
    ]
    out = model.generate_batch(["First.", "a" * 301], "tr", batch_size=2)
    assert [(w.tolist(), nt, ns) for w, nt, ns in out] == [
        ([[7, 7, 7]], 3, 1), ([[8, 8, 8, 10, 10, 10]], 6, 3),
    ]
    assert not out[0][0].is_inference()
    assert model.generate_batch([], "tr") == []
    model.generate_batch(["First.", "Second."], "tr", top_p=0.9)
    model.t3.mlx_enabled = False
    model.generate_batch(["First.", "Second."], "tr")
    model.s3gen.inference_batch.assert_called_once()
    assert model.t3.inference_batch.call_count == 1
    assert model.t3.inference.call_count == 5
    with pytest.raises(ValueError, match="batch_size"):
        model.generate_batch(["First."], "tr", batch_size=0)

    model.t3.mlx_enabled = True
    model.t3.inference_batch.return_value = [torch.tensor([i, 6562]) for i in range(12)]
    dozen = [str(i) for i in range(12)]
    out = model.generate_batch(dozen, "tr", batch_size=12)
    assert [w[0, 0].item() for w, _, _ in out] == list(range(12))
    model.generate_batch(dozen, "tr", batch_size=12, parallel_s3gen=False)
    model.s3gen.mlx_enabled = False
    model.generate_batch(dozen, "tr", batch_size=12)
    assert model.s3gen.inference_batch.call_count == 2
    with pytest.raises(ValueError, match="batch_size"):
        model.generate_batch(dozen, "tr", batch_size=13)
