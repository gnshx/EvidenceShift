#!/usr/bin/env python3
"""CPU-safe CLI evaluating baselines B1-B5 and combined calibrators over cached features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from evidenceshift.data.splits import make_group_three_way_split, make_lodo_splits
from evaluation.runner import evaluate_split_manifest, load_feature_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/lodo_halubench.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/tables/run"))
    parser.add_argument("--balance-source-domains", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    records = load_feature_records(args.features)
    seed = int(cfg.get("seed", 42))
    methods = cfg["methods"]
    alphas = [float(a) for a in cfg.get("target_risk_alphas", [0.10])]
    n_boot = int(cfg.get("n_bootstrap", 1000))
    n_bins = int(cfg.get("n_ece_bins", 10))

    if cfg.get("split_mode") == "lodo":
        manifests = make_lodo_splits(
            records,
            cal_fraction_from_source=float(cfg.get("cal_fraction_from_source", 0.25)),
            seed=seed,
        )
    else:
        manifests = [make_group_three_way_split(records, seed=seed)]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_reports = []
    for m in manifests:
        report = evaluate_split_manifest(
            records=records,
            manifest=m,
            methods=methods,
            target_risk_alphas=alphas,
            n_bootstrap=n_boot,
            n_ece_bins=n_bins,
            balance_source_domains=args.balance_source_domains,
            seed=seed,
        )
        all_reports.append(report)
        label = m.test_domain or "in_domain"
        print(f"\n=== Fold: {label} (n_test={report['n_test']}, pos={report['test_positive_rate']:.3f}) ===")
        for method_name, stats in report["methods"].items():
            if not stats.get("available"):
                print(f"  {method_name:24s} N/A ({stats.get('reason')})")
                continue
            r10 = stats["by_target_risk"].get("0.10", {}).get("test_locked", {})
            cov10 = r10.get("coverage", 0.0)
            rv10 = r10.get("risk_violation")
            rv_str = f"{rv10:+.3f}" if rv10 is not None and rv10 == rv10 else "N/A"
            print(
                f"  {method_name:24s} AURC={stats['aurc']:.4f} "
                f"ECE={stats['ece']:.4f} Brier={stats['brier']:.4f} "
                f"Cov@0.10={cov10:.3f} dRisk={rv_str}"
            )

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps({"config": cfg, "folds": all_reports}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved summary: {summary_path}")


if __name__ == "__main__":
    main()
