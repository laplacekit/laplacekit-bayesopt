from importlib import metadata

import laplacekit as lk
import laplacekit_bayesopt


def test_entry_point_loads_the_plugin_record():
    (ep,) = [
        ep
        for ep in metadata.entry_points(group="laplacekit.plugins")
        if ep.name == "laplacekit_bayesopt"
    ]

    assert ep.load() is laplacekit_bayesopt.plugin
    assert ep.load().supports == ">=1.0,<2"


def test_exports():
    assert laplacekit_bayesopt.__all__ == [
        "FSPLaplace",
        "LaplaceBoTorchSurrogate",
        "LaplaceDiscreteSurrogate",
        "LoRAFinetune",
        "LoRARegressor",
        "OnlineMarglik",
        "PosthocMarglik",
        "Prediction",
        "TextEncoder",
        "Trainer",
        "discrete_acqf",
        "llm",
    ]


def test_llm_loads_on_first_use():
    import subprocess
    import sys

    code = (
        "import sys, laplacekit_bayesopt as lkbo; "
        "assert 'laplacekit_bayesopt.llm' not in sys.modules; "
        "assert lkbo.LoRARegressor is lkbo.llm.LoRARegressor; "
        "assert lkbo.discrete_acqf.expected_improvement"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_plugins_lists_it():
    (info,) = [p for p in lk.plugins() if p.name == "laplacekit-bayesopt"]

    assert info.error is None and info.supported


def test_health_reports_botorch_and_gpytorch():
    checks = {c.name: c for c in laplacekit_bayesopt.health()}

    assert checks["botorch"].status == "ok"
    assert checks["botorch"].detail == metadata.version("botorch")
    assert checks["gpytorch"].status == "ok"


def test_version_is_the_installed_one():
    from importlib import metadata

    assert laplacekit_bayesopt.__version__ == metadata.version("laplacekit-bayesopt")
