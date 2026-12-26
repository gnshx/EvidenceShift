# Dataset Audit & Label Alignment

All counts and schemas below were inspected directly from source endpoints on the remote GPU rig (`2026-12-25`).

## 1. `PatronusAI/HaluBench` (Verified Live)
- **File:** `data/test-00000-of-00001.parquet` (single `test` split on Hugging Face Hub)
- **Shape:** `14,900` rows × `6` columns
- **Columns:** `id`, `passage`, `question`, `answer`, `label`, `source_ds`
- **Raw `label` values:** `PASS` (`7,730`), `FAIL` (`7,170`)
  - Mapped in EvidenceShift to `is_supported = 1` (`PASS`) and `is_supported = 0` (`FAIL`), `label_type = "faithfulness"`.

| `source_ds` | Domain / Task | `FAIL` | `PASS` | Total | `% PASS` |
|---|---|---:|---:|---:|---:|
| `FinanceBench` | Financial reports / filings | 500 | 500 | 1,000 | 50.0% |
| `pubmedQA` | Biomedical literature QA | 500 | 500 | 1,000 | 50.0% |
| `covidQA` | COVID-19 biomedical QA | 500 | 500 | 1,000 | 50.0% |
| `DROP` | Discrete reasoning over text | 500 | 500 | 1,000 | 50.0% |
| `RAGTruth` | Summarization/QA/Data2txt subset | 160 | 740 | 900 | **82.2%** |
| `halueval` | General QA hallucination benchmark | 5,010 | 4,990 | 10,000 | 49.9% |
| **Total** | | **7,170** | **7,730** | **14,900** | **51.9%** |

### Critical Research Caveats for `HaluBench`
1. **Severe dataset-size skew:** `halueval` accounts for `67.1%` of rows. Always report per-domain macro averages and optionally cap/balance training samples per domain.
2. **Severe class-prior shift on `RAGTruth`:** `82.2% PASS` vs. `50.0% PASS` everywhere else. Naive probability thresholds learned on balanced domains will systematically distort ECE and risk coverage on `RAGTruth` — this is a feature to study explicitly, not hide.
3. **No native retrieval corpus / multi-doc scores:** Rows contain a single `(passage, question, answer)` triple. Retrieval score (`B3`) and generator token logprobs (`B2`) are unavailable for pre-generated HaluBench triples unless paired with a retrieval corpus or regenerated on a local model.
4. **Grouping key:** Group splits by SHA-1 hash of normalized `passage` text to prevent identical passages leaking between `train`, `cal`, and `test`.
5. **Alignment with abstention:** `FAIL` indicates a hallucinated or unsupported answer relative to `passage`, *not* necessarily that the question was unanswerable from `passage`. Keep `should_abstain = None` for HaluBench and report `label_type = "faithfulness"`.

---

## 2. `ParticleMedia/RAGTruth` (Verified Live)
- **Source URLs:**
  - `https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/response.jsonl`
    - SHA-256: `e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073`
  - `https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/source_info.jsonl`
    - SHA-256: `0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b`
- **HaluBench Parquet SHA-256:** `c7e9cf966085ffae88d2947744418a05a26ea94380c35c238b9fc12ecb874cdc`
- **Verified `response.jsonl` keys:** `id`, `source_id`, `model`, `temperature`, `labels`, `split`, `quality`, `response`
- **Verified `source_info.jsonl` keys:** `source_id`, `task_type`, `source`, `source_info`, `prompt`
  - `task_type` ∈ `{"QA", "Summary", "Data2txt"}`
  - Note: for `Summary`, `source_info` is a raw string; for `QA` and `Data2txt`, `source_info` is a structured dict (e.g., `{"question": ..., "passages": ...}`).
- **Span-level `labels` entries:** `text`, `start`, `end`, `label_type`, `due_to_null`, `implicit_true`, `meta`.

### Verified Counts & Filtering Breakdown (`exclude_bad_quality=True`, `count_implicit_true_as_unsupported=True`)
- `sources_loaded`: `2,965` unique `source_id` groups
- `responses_seen`: `17,790`
- `dropped_bad_quality`: `173` (`quality != "good"`)
- `implicit_true_only_count`: `650` (`3.7%` of kept rows flip label if `implicit_true` is excluded!)
- `kept_examples`: `17,617` (`official_split`: `train = 14,942`, `test = 2,675`)

| `task_type` | `unsupported (0)` | `supported (1)` | Total | `% supported` |
|---|---:|---:|---:|---:|
| `QA` | 1,706 | 4,061 | 5,767 | **70.4%** |
| `Summary` | 1,684 | 3,971 | 5,655 | **70.2%** |
| `Data2txt` | 4,251 | 1,944 | 6,195 | **31.4%** |
| **Total** | **7,641** | **9,976** | **17,617** | **56.6%** |

*Notice the natural inverted prior on `Data2txt` (`31.4%` supported vs `70.4%` on `QA` and `70.2%` on `Summary`), directly paralleling the `82.2% PASS` shift on `HaluBench/RAGTruth`.*

### Critical Research Caveats for `RAGTruth`
1. **Domain mismatch with the pasted plan:** `RAGTruth` covers **MS MARCO QA, news summarization (CNN/DM etc.), and Yelp data-to-text** — NOT medical, scientific, financial, or technical docs. Use `HaluBench` (`FinanceBench`, `pubmedQA`, `covidQA`, `DROP`) and optionally `SciFact` for specialized-domain transfer.
2. **Quality filtering:** `quality` can be `"good"`, `"incorrect_refusal"`, `"truncated"`, etc. Always expose and log `exclude_bad_quality=True`; never treat a truncated answer with `labels=[]` as `"supported"`.
3. **`implicit_true` flag:** Some spans are ungrounded in context yet factually true in the real world (`implicit_true=True`). Under strict evidence-grounding rules (`count_implicit_true_as_unsupported=True`), these count as unsupported (`is_supported = 0`); run a sensitivity ablation toggling this flag.
4. **Leakage trap:** Multiple LLM responses share the same `source_id` (same passage/prompt). Always split strictly on `group_id = f"ragtruth:{source_id}"`, or respect the official `split` (`train` / `test`) with a group-disjoint `cal` subset carved strictly out of `train`!
5. **Cross-check overlap with `HaluBench`:** `HaluBench` embeds 900 rows tagged `source_ds="RAGTruth"`. **Never** train on `ParticleMedia/RAGTruth` and evaluate on `HaluBench/RAGTruth` without deduplicating overlapping prompts/passages!

---

## 3. Verified NLI Verifier Label Orders (Preventing Silent Inversion Bugs)

Verified directly from Hugging Face `config.json` on `2026-12-25`:
- `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`: `{0: "entailment", 1: "neutral", 2: "contradiction"}`
- `cross-encoder/nli-deberta-v3-small`: `{0: "contradiction", 1: "entailment", 2: "neutral"}`

`HFNLIVerifier` reads `model.config.id2label` dynamically at load time and fails loudly if any of `{entailment, neutral, contradiction}` is missing.
