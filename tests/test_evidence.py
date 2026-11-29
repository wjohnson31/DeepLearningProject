import copy

from moe_transformer.config import load_config
from moe_transformer.evidence import compare_runs


def test_matched_prefix_never_selects_a_later_dense_checkpoint():
    config = load_config("configs/milestone.yaml").to_dict()
    dense = {
        "directory": "dense", "config": config,
        "results": {"data_identity": "frozen", "token_exposures": 20480000,
                    "source": "TinyStories", "status": "complete",
                    "environment": {"device": "cuda", "device_name": "T4", "precision": "fp16"},
                    "forward_matmul_flops_per_token": 5505024},
        "evaluations": [{"step": 0, "token_exposures": 0, "ce": 1.},
                        {"step": 200, "token_exposures": 819200, "ce": 4.2},
                        {"step": 5000, "token_exposures": 20480000, "ce": 2.4}],
    }
    moe = copy.deepcopy(dense)
    moe["directory"] = "moe"
    moe["config"]["model"]["model_type"] = "moe"
    moe["results"].update(token_exposures=819200, status="partial", forward_matmul_flops_per_token=5508096)
    moe["evaluations"] = moe["evaluations"][:2]
    moe["evaluations"][1]["ce"] = 4.1
    comparison = compare_runs(dense, moe)
    assert comparison["controlled_prefix_available"]
    assert not comparison["controlled_completed_endpoint"]
    assert comparison["matched_prefix"]["dense_selected_step"] == 200
    assert comparison["matched_prefix"]["dense_ce"] == 4.2
    moe["results"]["environment"]["precision"] = "fp32"
    assert not compare_runs(dense, moe)["controlled_prefix_available"]
