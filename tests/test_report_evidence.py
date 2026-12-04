"""Check the statistical distinctions that affect the report's conclusions."""
import math
import statistics

import pytest

from scripts.report_tables import aggregate_results
from scripts.final_analysis import _mean_curve


def result(model, seed, ce):
    return {"model_id":model,"seed":seed,"split":"test","role":"endpoint",
            "ce":ce,"perplexity":math.exp(ce),"parameters":100,
            "forward_matmul_flops_per_token":200,"evaluated_target_tokens":128,
            "training_seconds":10+seed,"elapsed_seconds":20+seed}


def test_report_averages_per_run_ppl_and_uses_sample_sd():
    rows=[result("D1",i,ce) for i,ce in enumerate((0.0,1.0,2.0))]
    summary=aggregate_results(rows)[0]
    assert summary["n"]==3 and summary["seeds"]=="0,1,2"
    assert summary["mean_ce"]==1.0
    assert summary["sample_sd_ce"]==1.0
    assert summary["mean_perplexity"]==pytest.approx(statistics.mean([math.exp(i) for i in range(3)]))
    assert summary["mean_perplexity"]!=pytest.approx(math.exp(summary["mean_ce"]))
    assert summary["sample_sd_perplexity"]==pytest.approx(statistics.stdev([math.exp(i) for i in range(3)]))


def test_single_seed_ablation_has_undefined_spread():
    row=aggregate_results([result("M2",0,2.0)])[0]
    assert row["n"]==1 and row["sample_sd_ce"] is None and row["sample_sd_perplexity"] is None
    assert row["evidence_scope"]=="exploratory_single_seed"


def test_missing_seed_and_duplicate_seed_cannot_create_a_report_mean():
    rows=[result("D1",i,1.0) for i in range(3)]
    with pytest.raises(ValueError,match="seed coverage"):
        aggregate_results(rows[:2])
    with pytest.raises(ValueError,match="Duplicate"):
        aggregate_results(rows+[rows[0]])


def test_checkpoint_roles_and_splits_remain_separate_groups():
    rows=[result("D1",i,1.0) for i in range(3)]
    rows += [{**r,"role":"best_dev","ce":2.0,"perplexity":math.exp(2.0)} for r in rows]
    rows += [{**r,"split":"dev","ce":.5,"perplexity":math.exp(.5)} for r in rows[:3]]
    summary={(r["split"],r["role"]):r for r in aggregate_results(rows)}
    assert len(summary)==3
    assert summary["test","endpoint"]["mean_ce"]==1.0
    assert summary["test","best_dev"]["mean_ce"]==2.0
    assert summary["dev","endpoint"]["mean_ce"]==.5


def test_report_rejects_inconsistent_perplexity_or_denominator():
    rows=[result("D1",i,1.0) for i in range(3)]
    with pytest.raises(ValueError,match="CE/perplexity"):
        aggregate_results([{**rows[0],"perplexity":1.0}]+rows[1:])
    with pytest.raises(ValueError,match="evaluated_target_tokens"):
        aggregate_results([{**rows[0],"evaluated_target_tokens":256}]+rows[1:])


def test_learning_curve_spread_uses_matching_evaluation_grid():
    runs=[{"evaluations":[{"step":5000,"token_exposures":20480000,"ce":ce}]} for ce in (2.0,2.1,2.2)]
    point=_mean_curve(runs)[0]
    assert point["n"]==3
    assert point["mean_ce"]==pytest.approx(2.1)
    assert point["sample_sd_ce"]==pytest.approx(.1)
