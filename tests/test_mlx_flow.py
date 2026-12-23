import pytest
import torch

from chatterbox.models.s3gen.decoder import ConditionalDecoder
from chatterbox.models.s3gen.flow_matching import CausalConditionalCFM


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple silicon")
@torch.inference_mode()
def test_mlx_flow_matches_fixed_noise_mps():
    pytest.importorskip("mlx.core")
    from chatterbox.models.s3gen.mlx_flow import MLXFlow

    torch.manual_seed(42)
    estimator = ConditionalDecoder(channels=[64], num_heads=2, attention_head_dim=32,
                                   n_blocks=1, num_mid_blocks=1).to("mps").eval()
    decoder = CausalConditionalCFM(estimator=estimator).eval()
    accelerated = MLXFlow(estimator)
    for frames, steps in [(47, 10), (92, 3)]:
        mu = torch.randn(1, 80, frames, device="mps")
        cond = torch.randn_like(mu)
        speaker = torch.randn(1, 80, device="mps")
        mask = torch.ones(1, 1, frames, device="mps")
        noise = torch.randn_like(mu)

        def solve():
            return decoder(mu, mask, steps, spks=speaker, cond=cond, noised_mels=noise)[0]

        decoder.mlx_flow = None
        expected = solve()
        decoder.mlx_flow = accelerated
        torch.testing.assert_close(solve(), expected, atol=2e-4, rtol=2e-4)

        # Padded requests must still use the original attention mask.
        mask[:, :, -3:] = 0
        masked = solve()
        decoder.mlx_flow = None
        torch.testing.assert_close(masked, solve(), atol=0, rtol=0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple silicon")
@torch.inference_mode()
def test_mps_vocoder_preserves_unpadded_audio_and_length():
    from chatterbox.models.s3gen.f0_predictor import ConvRNNF0Predictor
    from chatterbox.models.s3gen.hifigan import HiFTGenerator

    torch.manual_seed(42)
    vocoder = HiFTGenerator(
        base_channels=32, upsample_rates=[8, 5, 3], upsample_kernel_sizes=[16, 11, 7],
        source_resblock_kernel_sizes=[7, 7, 11], source_resblock_dilation_sizes=[[1, 3, 5]] * 3,
        f0_predictor=ConvRNNF0Predictor(cond_channels=16),
    ).to("mps").eval()
    for frames in (63, 64, 65):
        mel = torch.randn(1, 80, frames, device="mps")
        torch.manual_seed(123)
        expected, _ = vocoder({"speech_feat": mel.transpose(1, 2)}, "mps")
        torch.manual_seed(123)
        actual, source = vocoder.inference(mel)
        assert actual.shape == (1, frames * 480)
        assert source.shape == (1, 1, frames * 480)
        torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=2e-4, rtol=2e-4)


@torch.inference_mode()
def test_s3_encoder_ignores_padding_in_lookahead():
    from chatterbox.models.s3gen.transformer.upsample_encoder import UpsampleConformerEncoder

    torch.manual_seed(42)
    encoder = UpsampleConformerEncoder(num_blocks=1, linear_units=32).eval()
    tokens = torch.randn(1, 39, 512)
    lengths = torch.tensor([tokens.size(1)])
    expected, _ = encoder(tokens, lengths)
    padded, mask = encoder(torch.nn.functional.pad(tokens, (0, 0, 0, 25)), lengths)
    assert mask.sum().item() == expected.size(1)
    torch.testing.assert_close(padded[:, :expected.size(1)], expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple silicon")
@torch.inference_mode()
def test_batched_mlx_flow_matches_individual_unpadded_solves():
    pytest.importorskip("mlx.core")
    from chatterbox.models.s3gen.mlx_flow import MLXFlow

    torch.manual_seed(23)
    estimator = ConditionalDecoder(channels=[64], num_heads=2, attention_head_dim=32,
                                   n_blocks=1, num_mid_blocks=1).to("mps").eval()
    decoder = CausalConditionalCFM(estimator=estimator).eval()
    decoder.mlx_flow = MLXFlow(estimator)
    mu = torch.randn(2, 80, 97, device="mps")
    cond = torch.randn_like(mu)
    speaker = torch.randn(2, 80, device="mps")
    noise = torch.randn_like(mu)
    mask = torch.ones(2, 1, 97, device="mps")
    mask[1, :, 43:] = 0
    # Deliberately nonzero padding may never influence valid frames.
    actual, _ = decoder(mu, mask, 10, spks=speaker, cond=cond, noised_mels=noise)
    for i, length in enumerate((97, 43)):
        sel = slice(i, i + 1)
        expected, _ = decoder(mu[sel, :, :length], mask[sel, :, :length], 10,
                              spks=speaker[sel], cond=cond[sel, :, :length],
                              noised_mels=noise[sel, :, :length])
        torch.testing.assert_close(actual[sel, :, :length], expected, atol=2e-4, rtol=2e-4)


def test_s3gen_pairs_similar_lengths_and_restores_order():
    from types import SimpleNamespace
    from chatterbox.models.s3gen import S3Gen

    groups = []

    def flow(tokens, *, speech_token_lens, **kwargs):
        groups.append(speech_token_lens.tolist())
        assert tokens.shape == (2, max(groups[-1]))
        return tokens.float().repeat_interleave(2, dim=-1).unsqueeze(1)

    def single(row, **kwargs):
        groups.append([len(row)])
        return row.repeat_interleave(2)[None].float(), None

    model = SimpleNamespace(
        device="cpu", mlx_enabled=True, flow=SimpleNamespace(token_mel_ratio=2),
        inference=single, flow_inference=flow, hift_inference=lambda x: (x[:, 0], None),
        trim_fade=torch.ones(1),
    )
    rows = [torch.full((n,), i + 1) for i, n in enumerate([95, 610, 181, 102, 89, 178])]
    waves = S3Gen.inference_batch(model, rows, {"prompt_token": torch.zeros(1, 250)})
    assert groups == [[610], [181, 178], [102, 95], [89]]
    for wave, row in zip(waves, rows, strict=True):
        torch.testing.assert_close(wave, row.repeat_interleave(2)[None].float())
