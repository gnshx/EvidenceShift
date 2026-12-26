"""End-to-end synthetic CPU-safe pipeline smoke test (explicitly is_mock=True)."""

import json
from pathlib import Path

from evidenceshift.calibration.estimator import METHOD_REGISTRY
from evidenceshift.data.corruptions import build_corruption_suite
from evidenceshift.data.splits import make_lodo_splits
from evidenceshift.retrieval.bm25 import score_given_documents
from evidenceshift.schemas import Document, Example, FeatureRecord, ModelConfidence, NLIProbs
from evidenceshift.verification.base import NLIVerifier
from evidenceshift.verification.features import extract_evidence_features
from evaluation.runner import evaluate_split_manifest, load_feature_records


class _SmokeMockNLI(NLIVerifier):
    model_id = "smoke-mock-nli"

    def predict_batch(self, pairs):
        out = []
        for premise, hyp in pairs:
            p, h = premise.lower(), hyp.lower()
            if "false" in p or "not " in p or "2024" in p:
                out.append(NLIProbs(0.05, 0.10, 0.85))
            elif any(tok in p for tok in h.split() if len(tok) > 4):
                out.append(NLIProbs(0.88, 0.08, 0.04))
            else:
                out.append(NLIProbs(0.10, 0.82, 0.08))
        return out


def test_end_to_end_synthetic_lodo_pipeline(tmp_path: Path) -> None:
    base_examples = []
    for dom in ("finance", "medical"):
        for i in range(12):
            base_examples.append(
                Example(
                    example_id=f"{dom}:{i}",
                    group_id=f"{dom}:g{i}",
                    dataset="synthetic",
                    domain=dom,
                    question=f"What happened to entity{i} in {dom} in 2019?",
                    documents=[
                        Document(
                            doc_id=f"{dom}:d{i}",
                            text=f"Entity{i} reported milestone{i} growth in 2019 in {dom}.",
                            domain=dom,
                            is_supporting=True,
                        )
                    ],
                    candidate_answer=f"Entity{i} reported milestone{i} growth in 2019.",
                    is_supported=1,
                    should_abstain=0,
                    label_type="faithfulness",
                    provenance="unit_test_synthetic",
                )
            )

    suite = build_corruption_suite(
        base_examples, conditions=("normal", "missing_evidence", "contradictory_evidence")
    )
    verifier = _SmokeMockNLI()
    jsonl_path = tmp_path / "features.jsonl"

    with jsonl_path.open("w", encoding="utf-8") as f:
        for ex in suite:
            retrieved = score_given_documents(ex.question, ex.documents)
            lp = -0.15 if ex.is_supported == 1 else -1.4
            conf = ModelConfidence(mean_logprob=lp, min_logprob=lp - 0.3, mean_entropy=0.2 if ex.is_supported else 1.2)
            feats, _ = extract_evidence_features(
                ex.question, ex.candidate_answer or "", retrieved, verifier, model_confidence=conf
            )
            rec = FeatureRecord(
                example_id=ex.example_id,
                group_id=ex.group_id,
                dataset=ex.dataset,
                domain=ex.domain,
                condition=ex.condition,
                label_type=ex.label_type,
                y_supported=int(ex.is_supported or 0),
                provenance=ex.provenance,
                features=feats,
                is_mock=True,
                model_id="mock-gen",
                verifier_id=verifier.model_id,
            )
            f.write(json.dumps(rec.to_dict()) + "\n")

    loaded = load_feature_records(jsonl_path)
    assert len(loaded) == len(suite)
    manifests = make_lodo_splits(loaded, cal_fraction_from_source=0.33, seed=42)
    assert len(manifests) == 2

    report = evaluate_split_manifest(
        records=loaded,
        manifest=manifests[0],
        methods=METHOD_REGISTRY,
        target_risk_alphas=(0.10, 0.20),
        n_bootstrap=50,
    )
    assert report["is_mock"] is True
    for method in METHOD_REGISTRY:
        assert report["methods"][method]["available"] is True
