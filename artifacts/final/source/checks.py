"""Small correctness checks, optionally using the real prepared training data."""
import argparse
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

from .config import load_config
from .data import DeterministicBatcher, TokenWindows, sha256_file, validate_processed_data
from .model import MoEFFN, build_model
from .runtime import (atomic_checkpoint, environment, load_checkpoint, seed_all,
                      select_device, source_identity, write_json)
from .routing_stats import summarize_counts
from .schedules import balancing_coefficient


def run_checks(config, device, updates=20):
    if updates < 1:
        raise ValueError("updates must be positive")
    metadata = validate_processed_data(config.data.output_dir)
    seed_all(config.seed)
    windows = TokenWindows(Path(config.data.output_dir) / "train.npy", config.data.context_length)
    batcher = DeterministicBatcher(windows, min(2, len(windows)), config.seed)
    x, y = batcher.next()
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert int(x.min()) >= 0 and int(x.max()) < config.data.vocab_size
    saved_batcher = batcher.state_dict()
    next_x, _ = batcher.next()
    batcher.load_state_dict(saved_batcher)
    assert torch.equal(next_x, batcher.next()[0])
    x, y = x.to(device), y.to(device)
    model = build_model(config).to(device)
    model.eval()
    with torch.no_grad():
        logits, aux = model(x, collect_router_stats=True)
        assert list(logits.shape) == [len(x), config.data.context_length, config.data.vocab_size]
        if config.model.model_type == "dense":
            assert aux["balance_loss"].item() == 0 and aux["router_z_loss"].item() == 0
            assert aux["routing_stats"] == {}
        else:
            assert torch.isfinite(aux["balance_loss"]) and torch.isfinite(aux["router_z_loss"])
            assert len(aux["routing_stats"]) == len(config.model.moe_layers)
        routing = {
            layer: {"counts": values.cpu().tolist(),
                    **summarize_counts(values.cpu().tolist(), x.numel(), config.model.top_k)}
            for layer, values in aux["routing_stats"].items()
        }
        altered = x.clone()
        split = x.shape[1] // 2
        altered[:, split:] = (altered[:, split:] + 1) % config.data.vocab_size
        changed_logits, _ = model(altered)
        causal_error = float((logits[:, :split] - changed_logits[:, :split]).abs().max())
        # Changing later tokens can change routed GEMM batch shapes and their
        # FP32 rounding, even though no earlier token uses future information.
        causal_tolerance = 1e-5 if config.model.model_type == "moe" else 1e-6
        torch.testing.assert_close(logits[:, :split], changed_logits[:, :split], rtol=0, atol=causal_tolerance)
        initial_ce = float(F.cross_entropy(logits.reshape(-1, config.data.vocab_size), y.reshape(-1)))
    router_gradient_norms = {}
    if config.model.model_type == "moe":
        probe, _ = model(x)
        # CE alone must reach the router, independently of auxiliary penalties.
        F.cross_entropy(probe.reshape(-1, config.data.vocab_size), y.reshape(-1)).backward()
        for name, module in model.named_modules():
            if isinstance(module, MoEFFN):
                grad = module.router.weight.grad
                assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
                router_gradient_norms[name] = float(grad.norm())
        model.zero_grad(set_to_none=True)
    initial_weights = model.token_embedding.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    # Disable dropout deliberately to make the repeated-batch check stable.
    for step in range(updates):
        optimizer.zero_grad(set_to_none=True)
        logits, auxiliary = model(x)
        alpha = balancing_coefficient(step, config.training.max_steps, config.moe.balance_policy,
                                      config.moe.alpha_start, config.moe.alpha_end)
        loss = (F.cross_entropy(logits.reshape(-1, config.data.vocab_size), y.reshape(-1))
                + alpha * auxiliary["balance_loss"]
                + config.moe.z_loss_coefficient * auxiliary["router_z_loss"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        logits, _ = model(x)
        final_ce = float(F.cross_entropy(logits.reshape(-1, config.data.vocab_size), y.reshape(-1)))
    assert final_ce < initial_ce
    assert not torch.equal(initial_weights, model.token_embedding.weight)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "check.pt"
        atomic_checkpoint(path, {"model": model.state_dict()})
        restored = build_model(config).to(device)
        restored.load_state_dict(load_checkpoint(path)["model"])
        restored.eval()
        with torch.no_grad():
            reloaded, _ = restored(x)
        torch.testing.assert_close(logits, reloaded, rtol=0, atol=0)
    return {
        "status": "passed", "source": metadata["source"], "device": str(device),
        "model_type": config.model.model_type, "precision": "fp32",
        "logit_shape": list(logits.shape), "parameters": model.unique_parameter_count(),
        "causal_max_absolute_error": causal_error, "repeated_batch_updates": updates,
        "causal_absolute_tolerance": causal_tolerance,
        "repeated_batch_initial_ce": initial_ce, "repeated_batch_final_ce": final_ce,
        "checkpoint_predictions_identical": True, "batch_shift_and_resume_passed": True,
        "initial_routing": routing, "ce_only_router_gradient_norms": router_gradient_norms,
        "interpretation": "correctness check only; not a trained experiment result",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/milestone.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="artifacts/checks.json")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--updates", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config, device = load_config(args.config), select_device(args.device)
    result = run_checks(config, device, args.updates)
    result.update(config=config.to_dict(), environment=environment(device, "fp32"),
                  data_identity=sha256_file(Path(config.data.output_dir) / "metadata.json"),
                  code_identity=source_identity())
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
