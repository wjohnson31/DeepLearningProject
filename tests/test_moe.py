"""Mathematical and integration checks for the milestone MoE reference."""
import json
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from moe_transformer.config import load_config
from moe_transformer.data import TokenWindows
from moe_transformer.evaluate import evaluate
from moe_transformer.model import DenseFFN, MoEFFN, build_model
from moe_transformer.prepare_data import prepare
from moe_transformer.routing_stats import summarize_counts
from moe_transformer.runtime import forward_flops, load_checkpoint, seed_all
from moe_transformer.train import train


@pytest.fixture
def moe_config(tmp_path):
    torch.set_num_threads(2)
    config = load_config("configs/smoke.yaml")
    config.model.model_type = "moe"
    config.model.dropout = .1
    config.moe.balance_policy = "scheduled"
    config.training.max_steps = 6
    config.training.eval_interval = 3
    config.data.output_dir = str(tmp_path / "data")
    config.data.target_train_tokens = 512
    config.data.target_dev_tokens = 113
    config.data.target_test_tokens = 128
    prepare(config, "synthetic")
    return config


@pytest.mark.parametrize("top_k", [1, 2])
def test_dispatch_matches_weighted_expert_oracle_and_handles_empty_experts(moe_config, top_k):
    settings = moe_config.model
    settings.top_k = top_k
    seed_all(7)
    ffn = MoEFFN(settings)
    with torch.no_grad():
        ffn.router.weight.zero_()
        ffn.router.bias.copy_(torch.tensor([2., 1., -1., -2.]))
    x = torch.randn(2, 5, settings.d_model)
    output, aux = ffn(x)
    probabilities = ffn.router(x).softmax(dim=-1)
    # A dense mathematical oracle executes all experts; dispatch must execute
    # only assigned experts yet equal this weighted sparse mixture.
    expected = sum(ffn.experts[index](x) * probabilities[..., index, None]
                   for index in range(top_k))
    torch.testing.assert_close(output, expected)
    assert aux["routing_stats"].tolist() == [10 if i < top_k else 0 for i in range(4)]
    assert not aux["routing_stats"].requires_grad
    (output.square().mean() + aux["balance_loss"] + .001 * aux["router_z_loss"]).backward()
    for index, expert in enumerate(ffn.experts):
        if index < top_k:
            assert expert.up.weight.grad is not None and expert.up.weight.grad.abs().sum() > 0
        else:
            assert expert.up.weight.grad is None
    for parameter in ffn.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
    fractions = summarize_counts(aux["routing_stats"].tolist(), 10, top_k)["fractions"]
    assert sum(fractions) == pytest.approx(1.)


def test_auxiliary_losses_match_closed_form_and_keep_ce_gate_gradient(moe_config):
    ffn = MoEFFN(moe_config.model)
    bias = torch.tensor([2., 1., -1., -2.])
    with torch.no_grad():
        ffn.router.weight.zero_()
        ffn.router.bias.copy_(bias)
    x = torch.randn(2, 3, moe_config.model.d_model)
    output, aux = ffn(x)
    torch.testing.assert_close(aux["balance_loss"], 4 * bias.softmax(0)[0])
    torch.testing.assert_close(aux["router_z_loss"], bias.logsumexp(0).square())
    # No auxiliary loss is used here: normalizing the top-1 gate to one would
    # disconnect the router from this prediction objective.
    target = torch.randint(0, output.size(-1), output.shape[:-1])
    F.cross_entropy(output.reshape(-1, output.size(-1)), target.reshape(-1)).backward()
    assert ffn.router.weight.grad is not None
    assert ffn.router.weight.grad.abs().sum() > 0
    assert torch.isfinite(ffn.router.weight.grad).all()


@pytest.mark.parametrize("top_k", [1, 2])
def test_dispatch_preserves_positions_for_noncontiguous_token_routes(moe_config, top_k):
    moe_config.model.top_k = top_k
    ffn = MoEFFN(moe_config.model)
    with torch.no_grad():
        ffn.router.weight.zero_()
        ffn.router.weight[:, :4].copy_(torch.eye(4))
        ffn.router.bias.zero_()
    x = torch.zeros(1, 5, moe_config.model.d_model)
    x[0, :, :4] = torch.tensor([[3., 2., -1., -2.], [-1., 3., 2., -2.],
                                [2., -1., 3., -2.], [-1., -2., 2., 3.], [3., 2., 1., 0.]])
    probabilities = ffn.router(x).softmax(-1)
    weights, indices = probabilities.topk(top_k, dim=-1)
    sparse_weights = torch.zeros_like(probabilities).scatter(-1, indices, weights)
    expected = sum(expert(x) * sparse_weights[..., index, None]
                   for index, expert in enumerate(ffn.experts))
    torch.testing.assert_close(ffn(x)[0], expected)


def test_moe_placement_causality_and_fp32_router_under_autocast(moe_config):
    seed_all(0)
    model = build_model(moe_config).eval()
    assert [isinstance(block.ffn, MoEFFN) for block in model.blocks] == [False, True, False, True]
    assert isinstance(model.blocks[0].ffn, DenseFFN)
    x = torch.randint(0, 64, (2, 16))
    changed = x.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % 64
    logits, aux = model(x, collect_router_stats=True)
    torch.testing.assert_close(logits[:, :8], model(changed)[0][:, :8], rtol=0, atol=1e-6)
    assert set(aux["routing_stats"]) == {"layer_2", "layer_4"}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, amp_aux = model(x)
    assert amp_aux["balance_loss"].dtype == amp_aux["router_z_loss"].dtype == torch.float32
    assert amp_aux["balance_loss"].requires_grad


def test_moe_evaluation_weights_counts_over_uneven_batches(moe_config):
    class KnownRouter(nn.Module):
        config = SimpleNamespace(top_k=2)

        def forward(self, x, collect_router_stats=False):
            selected = torch.stack((x % 4, (x + 1) % 4), dim=-1)
            counts = torch.bincount(selected.reshape(-1), minlength=4)
            return torch.zeros(*x.shape, 64), {"routing_stats": {"layer_2": counts}}

    model = KnownRouter()
    windows = TokenWindows(f"{moe_config.data.output_dir}/dev.npy", 16)
    result = evaluate(model, windows, 4, torch.device("cpu"))
    differently_batched = evaluate(model, windows, 3, torch.device("cpu"))
    x, _ = windows.get(list(range(len(windows))))
    selected = torch.stack((x % 4, (x + 1) % 4), dim=-1)
    expected = torch.bincount(selected.reshape(-1), minlength=4)
    assert result["routing_counts"]["layer_2"] == expected.tolist()
    assert result["routing_metrics"] == differently_batched["routing_metrics"]
    assert result["routing_metrics"]["layer_2"]["fractions"] == pytest.approx(
        (expected / (2 * x.numel())).tolist())
    assert model.training  # Evaluation restores the caller's mode.


def test_routing_metrics_detect_missing_assignments_and_persistent_neglect():
    uniform = summarize_counts([10, 10, 10, 10], 40, 1)
    assert uniform["normalized_entropy"] == pytest.approx(1.)
    collapsed = summarize_counts([40, 0, 0, 0], 40, 1)
    assert collapsed["normalized_entropy"] == 0 and collapsed["max_share"] == 1
    assert collapsed["inactive_experts"] == [1, 2, 3]
    with pytest.raises(ValueError, match="sum"):
        summarize_counts([39, 0, 0, 0], 40, 1)


def test_whole_model_flops_count_only_active_experts():
    config = load_config("configs/milestone.yaml")
    assert forward_flops(config) == 5_505_024
    config.model.model_type = "moe"
    assert forward_flops(config) == 5_508_096
    assert build_model(config).unique_parameter_count() == 4_367_624
    config.model.top_k = 2
    assert forward_flops(config) == 6_687_744


def test_scheduled_moe_trainer_resume_and_loss_accounting(moe_config, tmp_path):
    device = torch.device("cpu")
    full_dir, prefix_dir, resumed_dir = (tmp_path / name for name in ("full", "prefix", "resumed"))
    train(moe_config, full_dir, device)
    train(moe_config, prefix_dir, device, stop_after=3)
    train(moe_config, resumed_dir, device, resume=prefix_dir / "last.pt")
    full, resumed = (load_checkpoint(path / "last.pt") for path in (full_dir, resumed_dir))
    for name in full["model"]:
        torch.testing.assert_close(full["model"][name], resumed["model"][name], rtol=0, atol=0)
    assert full["evaluations"] == resumed["evaluations"]
    rows = [json.loads(line) for line in (full_dir / "train.jsonl").read_text().splitlines()]
    assert [row["alpha"] for row in rows] == pytest.approx([.01, .007, .004, .001, .001, .001])
    for row in rows:
        expected = row["ce"] + row["alpha"] * row["balance_loss"] + .001 * row["router_z_loss"]
        assert row["total_loss"] == pytest.approx(expected, abs=1e-6)
        assert math.isfinite(row["gradient_norm"]) and row["router_z_loss"] > 0
    assert all(row["routing_metrics"] for row in full["evaluations"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA validation runs in Colab")
def test_cuda_fp16_experts_preserve_fp32_routing(moe_config):
    model = build_model(moe_config).cuda()
    x = torch.randint(0, 64, (2, 16), device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        logits, aux = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, 64), x.reshape(-1))
        loss = loss + .01 * aux["balance_loss"] + .001 * aux["router_z_loss"]
    assert logits.dtype == torch.float16
    assert aux["balance_loss"].dtype == aux["router_z_loss"].dtype == torch.float32
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
