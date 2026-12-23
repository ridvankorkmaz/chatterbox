from dataclasses import dataclass
from itertools import islice
from pathlib import Path
import os

import librosa
import torch
import perth
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from huggingface_hub import snapshot_download

from ._generation import request_conditionals, text_chunks
from .models.t3 import T3
from .models.t3.modules.t3_config import T3Config
from .models.s3tokenizer import S3_SR, S3_TOKEN_RATE, drop_invalid_tokens
from .models.s3gen import S3GEN_SR, S3Gen
from .models.tokenizers import MTLTokenizer
from .models.voice_encoder import VoiceEncoder
from .models.t3.modules.cond_enc import T3Cond


REPO_ID = "ResembleAI/chatterbox"
DEFAULT_MULTILINGUAL_T3_MODEL = "t3_mtl23ls_v2.safetensors"
MULTILINGUAL_T3_MODELS = {
    "v2": "t3_mtl23ls_v2.safetensors",
    "t3_mtl23ls_v2": "t3_mtl23ls_v2.safetensors",
    "v3": "t3_mtl23ls_v3.safetensors",
    "t3_mtl23ls_v3": "t3_mtl23ls_v3.safetensors",
}

# Supported languages for the multilingual model
SUPPORTED_LANGUAGES = {
  "ar": "Arabic",
  "da": "Danish",
  "de": "German",
  "el": "Greek",
  "en": "English",
  "es": "Spanish",
  "fi": "Finnish",
  "fr": "French",
  "he": "Hebrew",
  "hi": "Hindi",
  "it": "Italian",
  "ja": "Japanese",
  "ko": "Korean",
  "ms": "Malay",
  "nl": "Dutch",
  "no": "Norwegian",
  "pl": "Polish",
  "pt": "Portuguese",
  "ru": "Russian",
  "sv": "Swedish",
  "sw": "Swahili",
  "tr": "Turkish",
  "zh": "Chinese",
}


def _resolve_multilingual_t3_model(t3_model: str | None) -> str:
    if t3_model is None:
        return DEFAULT_MULTILINGUAL_T3_MODEL
    if t3_model in MULTILINGUAL_T3_MODELS:
        return MULTILINGUAL_T3_MODELS[t3_model]
    if t3_model.endswith(".safetensors"):
        return t3_model
    raise ValueError(
        f"Unknown multilingual T3 model '{t3_model}'. "
        f"Expected one of {sorted(MULTILINGUAL_T3_MODELS)} or a .safetensors filename."
    )


def punc_norm(text: str) -> str:
    """
        Quick cleanup func for punctuation from LLMs or
        containing chars not seen often in the dataset
    """
    if len(text) == 0:
        return "You need to add some text for me to talk."

    # Capitalise first letter
    if text[0].islower():
        text = text[0].upper() + text[1:]

    # Remove multiple space chars
    text = " ".join(text.split())

    # Replace uncommon/llm punc
    punc_to_replace = [
        ("...", ", "),
        ("…", ", "),
        (":", ","),
        (" - ", ", "),
        (";", ", "),
        ("—", "-"),
        ("–", "-"),
        (" ,", ","),
        ("“", "\""),
        ("”", "\""),
        ("‘", "'"),
        ("’", "'"),
    ]
    for old_char_sequence, new_char in punc_to_replace:
        text = text.replace(old_char_sequence, new_char)

    # Add full stop if no ending punc
    text = text.rstrip(" ")
    sentence_enders = {".", "!", "?", "-", ",","、","，","。","？","！"}
    if not any(text.endswith(p) for p in sentence_enders):
        text += "."

    return text


@dataclass
class Conditionals:
    """
    Conditionals for T3 and S3Gen
    - T3 conditionals:
        - speaker_emb
        - clap_emb
        - cond_prompt_speech_tokens
        - cond_prompt_speech_emb
        - emotion_adv
    - S3Gen conditionals:
        - prompt_token
        - prompt_token_len
        - prompt_feat
        - prompt_feat_len
        - embedding
    """
    t3: T3Cond
    gen: dict

    def to(self, device):
        self.t3 = self.t3.to(device=device)
        for k, v in self.gen.items():
            if torch.is_tensor(v):
                self.gen[k] = v.to(device=device)
        return self

    def save(self, fpath: Path):
        arg_dict = dict(
            t3=self.t3.__dict__,
            gen=self.gen
        )
        torch.save(arg_dict, fpath)

    @classmethod
    def load(cls, fpath, map_location="cpu"):
        if isinstance(map_location, str):
            map_location = torch.device(map_location)
        kwargs = torch.load(fpath, map_location=map_location, weights_only=True)
        return cls(T3Cond(**kwargs['t3']), kwargs['gen'])


class ChatterboxMultilingualTTS:
    ENC_COND_LEN = 6 * S3_SR
    DEC_COND_LEN = 10 * S3GEN_SR

    def __init__(
        self,
        t3: T3,
        s3gen: S3Gen,
        ve: VoiceEncoder,
        tokenizer: MTLTokenizer,
        device: str,
        conds: Conditionals = None,
    ):
        self.sr = S3GEN_SR  # sample rate of synthesized audio
        self.t3 = t3
        self.s3gen = s3gen
        self.ve = ve
        self.tokenizer = tokenizer
        self.device = device
        self.conds = conds
        # self.watermarker = perth.PerthImplicitWatermarker() # rid1

    @classmethod
    def get_supported_languages(cls):
        """Return dictionary of supported language codes and names."""
        return SUPPORTED_LANGUAGES.copy()

    @classmethod
    def from_local(
        cls,
        ckpt_dir,
        device,
        t3_model: str | None = None,
    ) -> 'ChatterboxMultilingualTTS':
        ckpt_dir = Path(ckpt_dir)
        if (t3_model is None and not (ckpt_dir / DEFAULT_MULTILINGUAL_T3_MODEL).is_file()
                and (ckpt_dir / MULTILINGUAL_T3_MODELS["v3"]).is_file()):
            t3_model = "v3"
        t3_model = _resolve_multilingual_t3_model(t3_model)
        if not (ckpt_dir / t3_model).is_file():
            raise FileNotFoundError(ckpt_dir / t3_model)

        # Checkpoints may contain CUDA tensors from a different device.
        map_location = torch.device("cpu")

        ve = VoiceEncoder()
        ve.load_state_dict(
            torch.load(ckpt_dir / "ve.pt", map_location=map_location, weights_only=True)
        )
        ve.to(device).eval()

        t3 = T3(T3Config.multilingual())
        t3_state = load_safetensors(ckpt_dir / t3_model)
        if "model" in t3_state.keys():
            t3_state = t3_state["model"][0]
        t3.load_state_dict(t3_state)
        t3.to(device).eval()

        s3gen = S3Gen()
        s3gen.load_state_dict(
            torch.load(ckpt_dir / "s3gen.pt", map_location=map_location, weights_only=True)
        )
        s3gen.to(device).eval()

        tokenizer = MTLTokenizer(
            str(ckpt_dir / "grapheme_mtl_merged_expanded_v1.json")
        )

        conds = None
        if (builtin_voice := ckpt_dir / "conds.pt").exists():
            conds = Conditionals.load(builtin_voice, map_location=map_location).to(device)

        return cls(t3, s3gen, ve, tokenizer, device, conds=conds)

    @classmethod
    def from_pretrained(
        cls,
        device: torch.device,
        t3_model: str | None = None,
    ) -> 'ChatterboxMultilingualTTS':
        # Check if MPS is available on macOS
        if torch.device(device).type == "mps" and not torch.backends.mps.is_available():
            if not torch.backends.mps.is_built():
                print("MPS not available because the current PyTorch install was not built with MPS enabled.")
            else:
                print("MPS not available because the current MacOS version is not 12.3+ and/or you do not have an MPS-enabled device on this machine.")
            device = "cpu"

        t3_model = _resolve_multilingual_t3_model(t3_model)
        ckpt_dir = Path(
            snapshot_download(
                repo_id=REPO_ID,
                repo_type="model",
                revision="main",
                allow_patterns=["ve.pt", t3_model, "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json"],
                token=os.getenv("HF_TOKEN"),
            )
        )
        return cls.from_local(ckpt_dir, device, t3_model=t3_model)
    
    def prepare_conditionals(self, wav_fpath, exaggeration=0.5):
        """Set the voice to use for future calls without a prompt."""
        self.conds = self._build_conditionals(wav_fpath, exaggeration)

    @torch.inference_mode()
    def _build_conditionals(self, wav_fpath, exaggeration):
        ## Load reference wav
        s3gen_ref_wav, _sr = librosa.load(wav_fpath, sr=S3GEN_SR)

        ref_16k_wav = librosa.resample(s3gen_ref_wav, orig_sr=S3GEN_SR, target_sr=S3_SR)

        s3gen_ref_wav = s3gen_ref_wav[:self.DEC_COND_LEN]
        s3gen_ref_dict = self.s3gen.embed_ref(s3gen_ref_wav, S3GEN_SR, device=self.device)

        # Speech cond prompt tokens
        t3_cond_prompt_tokens = None
        if plen := self.t3.hp.speech_cond_prompt_len:
            s3_tokzr = self.s3gen.tokenizer
            t3_cond_prompt_tokens, _ = s3_tokzr.forward([ref_16k_wav[:self.ENC_COND_LEN]], max_len=plen)
            t3_cond_prompt_tokens = torch.atleast_2d(t3_cond_prompt_tokens).to(self.device)

        # Voice-encoder speaker embedding
        ve_embed = torch.from_numpy(self.ve.embeds_from_wavs([ref_16k_wav], sample_rate=S3_SR))
        ve_embed = ve_embed.mean(axis=0, keepdim=True).to(self.device)

        t3_cond = T3Cond(
            speaker_emb=ve_embed,
            cond_prompt_speech_tokens=t3_cond_prompt_tokens,
            emotion_adv=exaggeration * torch.ones(1, 1, 1),
        ).to(device=self.device)
        return Conditionals(t3_cond, s3gen_ref_dict)

    def generate(
        self,
        text,
        language_id,
        audio_prompt_path=None,
        exaggeration=0.5,
        cfg_weight=0.5,
        temperature=0.8,
        repetition_penalty=1.2,
        min_p=0.05,
        top_p=1.0,
    ):
        """Return audio and total text and speech token counts across all chunks."""
        return self.generate_batch(
            [text], language_id, audio_prompt_path=audio_prompt_path, exaggeration=exaggeration,
            cfg_weight=cfg_weight, temperature=temperature, repetition_penalty=repetition_penalty,
            min_p=min_p, top_p=top_p, batch_size=1,
        )[0]

    @torch.no_grad()
    def generate_batch(
        self, texts, language_id, *, audio_prompt_path=None, exaggeration=0.5,
        cfg_weight=0.5, temperature=0.8, repetition_penalty=1.2, min_p=0.05,
        top_p=1.0, batch_size=4, parallel_s3gen=True,
    ):
        """Return one (waveform, text count, speech count) per text, in order.

        Use small groups of similar-length passages with the same voice.
        MLX batches T3 when top_p is 1. With MLX S3Gen enabled, the
        acoustic model also batches compatible lengths in pairs. Set
        parallel_s3gen=False to render speech tokens one passage at a time.
        """
        if isinstance(texts, str):
            raise TypeError("Pass a sequence of texts or call generate for one string")
        if not isinstance(batch_size, int) or not 1 <= batch_size <= 12:
            raise ValueError("batch_size must be between 1 and 12")
        texts = list(texts)
        if not texts:
            return []
        # Validate language_id
        if language_id and language_id.lower() not in SUPPORTED_LANGUAGES:
            supported_langs = ", ".join(SUPPORTED_LANGUAGES.keys())
            raise ValueError(
                f"Unsupported language_id '{language_id}'. "
                f"Supported languages: {supported_langs}"
            )
        
        if audio_prompt_path:
            conds = self._build_conditionals(audio_prompt_path, exaggeration)
        else:
            conds = request_conditionals(self.conds, exaggeration)

        def encode(chunk):
            return self.tokenizer.text_to_tokens(
                punc_norm(chunk), language_id=language_id.lower() if language_id else None
            )

        hp = self.t3.hp

        def chunks():
            for index, text in enumerate(texts):
                for tokens in text_chunks(text, encode, hp.max_text_tokens):
                    tokens = F.pad(tokens, (1, 0), value=hp.start_text_token)
                    yield index, F.pad(tokens, (0, 1), value=hp.stop_text_token)

        sampling = dict(
            max_new_tokens=1000, temperature=temperature, cfg_weight=cfg_weight,
            repetition_penalty=repetition_penalty, min_p=min_p,
        )
        audio = [[] for _ in texts]
        text_counts = [0] * len(texts)
        speech_counts = [0] * len(texts)
        pending = chunks()
        if top_p != 1.0 or not self.t3.mlx_enabled:
            batch_size = 1
        while group := list(islice(pending, batch_size)):
            if len(group) == 1:
                rows = self.t3.inference(
                    t3_cond=conds.t3, text_tokens=group[0][1], top_p=top_p, **sampling,
                )
            else:
                rows = self.t3.inference_batch(conds.t3, [tokens for _, tokens in group], **sampling)
            sequences = [drop_invalid_tokens(row.cpu()) for row in rows]
            if len(sequences) > 1 and parallel_s3gen and self.s3gen.mlx_enabled:
                waves = self.s3gen.inference_batch(sequences, ref_dict=conds.gen)
            else:
                waves = [self.s3gen.inference(speech_tokens=seq.to(self.device), ref_dict=conds.gen)[0]
                         for seq in sequences]
            for (index, tokens), speech, wav in zip(group, sequences, waves, strict=True):
                # The last speech token before EOS can contain ~40 ms of noise.
                samples = max(1, len(speech) - 1) * (S3GEN_SR // S3_TOKEN_RATE)
                audio[index].append(wav.cpu()[..., :samples])
                text_counts[index] += tokens.shape[-1]
                speech_counts[index] += len(speech)
        return [(torch.cat(parts, dim=-1), nt, ns)
                for parts, nt, ns in zip(audio, text_counts, speech_counts)]
