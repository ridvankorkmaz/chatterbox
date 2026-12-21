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
