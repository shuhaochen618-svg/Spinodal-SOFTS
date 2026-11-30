"""Stage 5: Publication-Grade 8-Figure Python Suite + Elsevier Graphical Abstract (`Spinodal-SOFTS`).

Exclusively uses Python (`matplotlib`, `numpy`, `scipy`, `torch`) via `figures_pkg` with 100%
programmatic binding to certified 5-seed Stage 1-4 `.npz`, `.csv`, and `.json` artifacts:
  - `fig1_framework`                                    : Reserved architectural slot for author custom flowchart (`a`--`d`)
  - `fig2_singularity_and_spinodal_manifold`            : 6-panel (`a`--`f`) LFP plateau singularity & 3D spinodal manifold
  - `fig3_global_benchmarks_and_distributions`          : 6-panel (`a`--`f`) 298-cell benchmarks, forest, radar, raincloud, ECDF & CD
  - `fig4_transfer_ablations_and_edge_pareto`           : 6-panel (`a`--`f`) cross-polarity transfer, slopegraph, ablations & Pareto
  - `fig5_stress_tests_and_knee_trajectories`           : 6-panel (`a`--`f`) voltage drift, raw decimation, blackout & knee tracking
  - `fig6_conformal_3d_surface_and_calibration`         : 6-panel (`a`--`f`) 3D JA-CP risk manifold, PAVA tertiles & 298c coverage audit
  - `fig7_triple_external_physical_validation`          : 6-panel (`a`--`f`) pulse DCIR, 1,000-pt Qdlin & Tesla 106s EV pack validation
  - `fig8_electrochemical_attribution_and_regime_map`   : 6-panel (`a`--`f`) waveform saliency, 3D SHAP surface, waterfalls & 5x6 map
  - `Graphical_Abstract`                                : Wide 3-zone Elsevier Graphical Abstract (.pdf, .svg, 450 DPI .png)
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List

from config import FIGURES_DIR, RESULTS_DIR, cleanup_memory, ensure_dirs, log_resource_status
from figures_pkg.fig1_placeholder import make_fig1_framework_placeholder
from figures_pkg.fig2_manifold import make_fig2_singularity_and_spinodal_manifold
from figures_pkg.fig3_benchmarks import make_fig3_global_benchmarks_and_distributions
from figures_pkg.fig4_transfer_ablation import make_fig4_transfer_ablations_and_edge_pareto
from figures_pkg.fig5_stress_knee import make_fig5_stress_tests_and_knee_trajectories
from figures_pkg.fig6_conformal_3d import make_fig6_conformal_3d_surface_and_calibration
from figures_pkg.fig7_external_physics import make_fig7_triple_external_physical_validation
from figures_pkg.fig8_attribution_phase import make_fig8_electrochemical_attribution_and_regime_map
from figures_pkg.fig_graphical_abstract import make_graphical_abstract

EXPECTED_STEMS = {
    "fig1_framework",
    "fig2_singularity_and_spinodal_manifold",
    "fig3_global_benchmarks_and_distributions",
    "fig4_transfer_ablations_and_edge_pareto",
    "fig5_stress_tests_and_knee_trajectories",
    "fig6_conformal_3d_surface_and_calibration",
    "fig7_triple_external_physical_validation",
    "fig8_electrochemical_attribution_and_regime_map",
    "Graphical_Abstract",
}


def main() -> None:
    t0 = time.time()
    ensure_dirs()
    print("=== STAGE 5 START: Generating Figure 1 Slot + 42-Panel Figures 2-8 + Graphical Abstract ===", flush=True)
    log_resource_status("Stage5-Init")

    # Remove stale legacy figure stems while preserving FIGURE1_DRAWING_GUIDE.md
    for fn in os.listdir(FIGURES_DIR):
        stem_f, ext_f = os.path.splitext(fn)
        if ext_f.lower() in (".pdf", ".svg", ".png") and stem_f not in EXPECTED_STEMS:
            os.remove(os.path.join(FIGURES_DIR, fn))

    all_items: List[Dict[str, Any]] = []
    generators = [
        make_fig1_framework_placeholder,
        make_fig2_singularity_and_spinodal_manifold,
        make_fig3_global_benchmarks_and_distributions,
        make_fig4_transfer_ablations_and_edge_pareto,
        make_fig5_stress_tests_and_knee_trajectories,
        make_fig6_conformal_3d_surface_and_calibration,
        make_fig7_triple_external_physical_validation,
        make_fig8_electrochemical_attribution_and_regime_map,
        make_graphical_abstract,
    ]
    for gen_fn in generators:
        gen_fn(all_items)
        cleanup_memory()

    main_figs = [it for it in all_items if not it["is_graphical_abstract"]]
    ga_item = next(it for it in all_items if it["is_graphical_abstract"])

    out_json = os.path.join(RESULTS_DIR, "stage5_figures_manifest.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_figures": len(main_figs),
                "n_data_panels_fig2_to_fig8": 42,
                "figure1_reserved_for_author": True,
                "figures": main_figs,
                "graphical_abstract": ga_item,
                "elapsed_sec": round(time.time() - t0, 2),
            },
            f,
            indent=2,
        )

    log_resource_status("Stage5-Complete")
    print(
        f"=== STAGE 5 COMPLETE: {len(main_figs)}/8 figures (Fig.1 slot + 42 data panels) "
        f"+ Graphical_Abstract exported in {time.time()-t0:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
