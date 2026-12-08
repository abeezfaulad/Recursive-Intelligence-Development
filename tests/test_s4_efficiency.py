import pytest
from rid.benchmarks.s4_efficiency import run_s4_fixed_quality


def test_s4_fixed_quality_curve_is_paired():
    rows,summary=run_s4_fixed_quality(seeds=3,train_sizes=(32,64),
        development_size=64,query_size=64,quality_target=0.5,repetitions=3)
    assert len(rows)==6
    assert {r["method"] for r in rows}=={"linear","relational"}
    assert {r["seed"] for r in rows}=={0,1,2}
    assert all(r["selected_train_rows"] in (32,64) for r in rows)
    assert all(r["query_mse"]>=0 for r in rows)
    assert summary["independent_seed_units"]==3
    assert "query_mse_relational_minus_linear" in summary["paired_differences"]


@pytest.mark.parametrize("kwargs",[
    {"seeds":1},{"repetitions":2},{"train_sizes":(64,32)},
    {"train_sizes":(16,16)},{"quality_target":float("nan")},
])
def test_s4_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        run_s4_fixed_quality(**kwargs)


# The CI workflow also executes the full fixed-quality pilot after these contract tests.
