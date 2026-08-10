from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_plot_module():
    script = Path(__file__).parents[1] / "scripts" / "plot_manuscript_figures.py"
    spec = importlib.util.spec_from_file_location("plot_manuscript_figures", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scenario_mechanism_figure_exports_all_submission_formats(
    tmp_path: Path,
) -> None:
    module = _load_plot_module()

    module.configure_style()
    module.plot_scenario_mechanisms(tmp_path)

    stem = tmp_path / "F2-scenario-mechanisms-intervention-probes"
    for suffix in (".pdf", ".svg", ".png"):
        output = stem.with_suffix(suffix)
        assert output.is_file()
        assert output.stat().st_size > 1_000

    svg = stem.with_suffix(".svg").read_text(encoding="utf-8")
    for required_label in ("Crossing", "Rear-end", "Cut-in", "not to scale"):
        assert required_label in svg
