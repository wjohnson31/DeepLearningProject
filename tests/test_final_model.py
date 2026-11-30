import pytest
import torch

from moe_transformer.config import _construct, load_config, save_config
from moe_transformer.model import build_model
from moe_transformer.runtime import forward_flops, seed_all


@pytest.mark.parametrize("kind,k,widths,cost", [
    ("dense", 1, None, 5_505_024),
    ("moe", 1, None, 5_508_096),
    ("dense", 1, [768, 1536, 768, 1536], 6_684_672),
    ("moe", 2, None, 6_687_744),
])
def test_final_cost_controls(kind, k, widths, cost):
    config = load_config("configs/milestone.yaml")
    config.model.model_type, config.model.top_k = kind, k
    config.model.dense_ffn_widths = widths
    assert forward_flops(config) == cost
    model = build_model(config)
    if widths:
        assert [block.ffn.up.out_features for block in model.blocks] == widths
    assert model.unique_parameter_count() < 20_000_000


@pytest.mark.parametrize("widths", [[], [64], [64]*5, [64,0,64,64],
                                  [64,-1,64,64], [64,True,64,64],
                                  [64,64.0,64,64], (64,)*4, 64])
def test_invalid_dense_widths(widths):
    config = load_config("configs/smoke.yaml")
    config.model.dense_ffn_widths = widths
    with pytest.raises(ValueError, match="dense_ffn_widths"):
        config.validate()


def test_moe_width_override_is_ambiguous():
    config = load_config("configs/smoke_moe.yaml")
    config.model.dense_ffn_widths = [64]*4
    with pytest.raises(ValueError, match="dense_ffn_widths"):
        config.validate()


def test_legacy_default_state_and_config_compatibility(tmp_path):
    raw = load_config("configs/smoke.yaml").to_dict()
    raw["model"].pop("dense_ffn_widths")
    legacy = _construct(raw)
    explicit = _construct(raw)
    explicit.model.dense_ffn_widths = [explicit.model.d_ff]*4
    seed_all(123)
    first = build_model(legacy)
    seed_all(123)
    second = build_model(explicit)
    assert list(first.state_dict()) == list(second.state_dict())
    for key, value in first.state_dict().items():
        assert torch.equal(value, second.state_dict()[key]), key
    second.load_state_dict(first.state_dict(), strict=True)
    path = tmp_path / "config.yaml"
    save_config(explicit, path)
    assert load_config(path).to_dict() == explicit.to_dict()
