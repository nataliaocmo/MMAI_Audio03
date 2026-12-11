# Qwen3-ASR Evaluation with Named-Entity Context

## Executive summary

On 1,000 WorldSpeech (`en_us`) samples, adding spaCy-extracted entities reduced corpus WER from 12.70% to 12.32% (−0.379 percentage points; −2.99% relative) and corpus CER from 8.12% to 7.85% (−0.272 pp; −3.35% relative). The perfect-transcription rate (WER = 0, our accuracy proxy) increased from 22.2% to 23.5%. This is a small but consistent aggregate gain, not a universal improvement: WER improved on 88 samples, was unchanged on 867, and worsened on 45. Because the setup uses entities from the reference transcript, it measures oracle context rather than a deployable NER+ASR system.

## Experimental setup

- **Model:** `Qwen/Qwen3-ASR-1.7B-hf`, English (`en`), with up to 256 new tokens; paired comparison with no prompt and with an entity prompt.
- **Dataset:** `disco-eth/WorldSpeech`, `en_us` subset, `test` split. `metrics_summary.json` declares `samples: 1000`, and the CSV contains 1,000 prediction rows.
- **Selection and filters:** up to 1,000 samples, seed 42, and the frozen manifest `data/sample_ids.json`; non-empty transcript, `dnsmos_ovr >= 3.0`, and duration from 3 through 15 seconds inclusive. Audio is converted to mono and resampled to 16 kHz.
- **NER and context:** `src/model.py` loads `en_core_web_trf` and falls back to `en_core_web_sm` if unavailable. It extracts unique entities in source order from the reference transcript and passes them as the second inference's prompt. The saved results do not identify which spaCy model was installed; context comes from the reference text, not the audio.
- **Evaluation:** lowercase normalization, punctuation removal, and whitespace collapsing (`lab6`); per-sample WER/CER and corpus metrics. Error counts are based on word alignment.

## Dataset Construction & Schema

The source is `disco-eth/WorldSpeech`, `en_us` subset, `test` split (CC BY-NC
4.0). Filtering for a non-empty `human_transcript`, `dnsmos_ovr >= 3.0`, and
duration 3–15 seconds inclusive yields approximately 7,949 candidates. The
1,000-item Parquet is a reproducible seed-42 shuffled subset, capped at 1,000
IDs frozen in `data/sample_ids.json` for fast iteration. The separate
`configs/eval_config_full.yaml` evaluates the entire filtered pool and saves
its IDs to `data/sample_ids_full.json` for comparison at greater statistical
stability. Exported audio is mono, resampled to 16 kHz, and encoded as PCM-16
WAV bytes. The two prediction passes are joined to dataset samples by ID.

| Column | Type | Definition |
|---|---|---|
| `id` | string | WorldSpeech `segment_id`. |
| `language` | string | Dataset language/subset code, e.g. `en_us`. |
| `audio` | struct `{bytes: binary, path: string}` | 16 kHz mono PCM-16 WAV; path is `<id>.wav`. |
| `groundtruth_transcript` | string | Raw, cased and punctuated `human_transcript`. |
| `groundtruth_transcript_normalized` | string | Normalized lowercase reference from `predictions.csv`, used for WER. |
| `prediction_baseline` | string | Qwen3-ASR prediction without entity context. |
| `prediction_entity_context` | string | Qwen3-ASR prediction with reference-entity pre-conditioning. |
| `entities_spacy_reference` | string | spaCy NER entities from the ground truth; `""` means none (759/1,000 rows have entities in the frozen subset). |
| `wer_baseline` | float64 | Per-row baseline WER. |
| `wer_entity_context` | float64 | Per-row entity-context WER. |
| `audio_quality_dnsmos_ovr` | float64 | Microsoft DNSMOS overall perceptual waveform quality, 1–5, independent of transcript content; **not WER**. |
| `duration_sec` | float64 | Clip duration in seconds. |

## Subset (`N = 1,000`) vs. Full Filtered Pool (`N ≈ 7,949`) Comparison

| Metric | Subset (`N = 1,000`) | Full filtered pool (`N ≈ 7,949`) |
|---|---:|---:|
| Corpus WER, baseline | 12.7018% | TBD (run on JupyterHub) |
| Corpus WER, entity context | 12.3226% | TBD (run on JupyterHub) |
| Mean per-row WER, baseline | 16.9639% | TBD (run on JupyterHub) |
| Mean per-row WER, entity context | 16.5780% | TBD (run on JupyterHub) |
| Corpus CER, baseline | 8.1234% | TBD (run on JupyterHub) |
| Corpus CER, entity context | 7.8509% | TBD (run on JupyterHub) |
| Perfect transcription rate, baseline | 22.2% (222/1,000) | TBD (run on JupyterHub) |
| Perfect transcription rate, entity context | 23.5% (235/1,000) | TBD (run on JupyterHub) |

## Quantitative results (No context vs. NER context)

| Metric | No context | NER context | Change |
|---|---:|---:|---:|
| Samples | 1,000 | 1,000 | — |
| Corpus WER | 0.127018 (12.7018%) | 0.123226 (12.3226%) | −0.003792 (−0.3792 pp; −2.99% relative) |
| Mean WER | 0.169639 (16.9639%) | 0.165780 (16.5780%) | −0.003859 |
| Median WER | 0.089087 (8.9087%) | 0.084524 (8.4524%) | −0.004563 |
| Corpus CER | 0.081234 (8.1234%) | 0.078509 (7.8509%) | −0.002725 (−0.2725 pp; −3.35% relative) |
| Mean CER | 0.126429 (12.6429%) | 0.124369 (12.4369%) | −0.002060 |
| Median CER | 0.043597 (4.3597%) | 0.041921 (4.1921%) | −0.001676 |
| `perfect_wer_ratio` | 0.222 (222; 22.2%) | 0.235 (235; 23.5%) | +0.013 (+13 samples; +1.3 pp) |
| Substitutions | 1,225 | 1,117 | −108 |
| Deletions | 653 | 651 | −2 |
| Insertions | 1,371 | 1,384 | +13 |
| Hits (`hits`) | 23,701 | 23,811 | +110 |

The number of aligned reference words (`N`) is 25,579 in both conditions. Overall, word errors (substitutions + deletions + insertions) decreased by 97, mainly because of fewer substitutions; insertions increased slightly. In the paired CSV analysis, WER improved in 88/1,000 cases (8.8%), worsened in 45 (4.5%), and was unchanged in 867 (86.7%). For CER, it improved in 94, worsened in 44, and was unchanged in 862.

## Effect by context availability (NER diagnostic)

The aggregate numbers mix items that received an entity prompt with items that received none. Following the lab's grouped diagnostic, the paired CSV was split on the non-empty `entities` column:

| Group | n | Mean WER no → with ctx | Δ WER | Mean CER no → with ctx | Perfect (WER = 0) | Improved / degraded / unchanged |
|---|---:|---:|---:|---:|---:|---:|
| All items | 1,000 | 0.1696 → 0.1658 | −0.0039 | 0.1264 → 0.1244 | 222 → 235 | 88 / 45 / 867 |
| ≥1 entity | 759 (75.9%) | 0.1460 → 0.1409 | **−0.0051** | 0.1042 → 0.1014 | 153 → 166 | 88 / 45 / 626 |
| No entity | 241 (24.1%) | 0.2442 → 0.2442 | 0.0000 | 0.1966 → 0.1966 | 69 → 69 | 0 / 0 / 241 |

All 241 no-entity prediction pairs are identical: `extract_entities()` returns `None` and both conditions call the model with `prompt=None`. Every improvement and degradation therefore occurs in the entity-bearing 75.9% of the test set, and the all-items mean dilutes the intervention effect by roughly a quarter. On the entity subset, the paired mean ΔWER is −0.0051 with a normal-approximation 95% interval of [−0.0089, −0.0013]; the median ΔWER is 0, so the gain is an average effect, not a per-item guarantee. The entity-bearing items are also easier at baseline (14.60% vs. 24.42% WER), most likely because longer, more formal utterances both contain more names and transcribe better; the subgroup comparison is therefore descriptive, not causal.

**NER yield:** 75.9% of references yield at least one entity (mean 2.28 entities per entity-bearing item, 1.73 across all items). This is the ceiling for how often entity pre-conditioning can be applied at all; in practice only 133/759 (17.5%) of those items changed. The lab's casing diagnostic (uppercase share of labels) cannot be reconstructed because the CSV stores normalized lowercase labels.

A dose–response breakdown shows that the benefit is concentrated in items with multiple entities:

| Entities in prompt | n | Mean Δ WER | Items with changed WER |
|---|---:|---:|---:|
| 1 | 295 | +0.0005 | 19 |
| 2 | 217 | −0.0080 | 38 |
| 3 | 119 | −0.0095 | 29 |
| 4+ | 128 | −0.0088 | 47 |

## Error analysis and examples

The following text and error values are normalized as they appear in `predictions.csv`.

**Common error kinds.** Applying the lab's entity-containment test (an entity counts as recognized only when every word of it appears in the prediction) to the 133 rows whose WER changed gives: `entity_substitution` 96 rows, `other` 35, `short_reference_mismatch` 1, `number_format` 1. The categories are heuristic and assigned in that priority order; a row counted as `entity_substitution` may have been corrected *or* broken by the context. The most frequently missed entities include `000` (18 rows), `speaker` (13), `america` (7), `5 minutes` (6) and `10` (4). Several extracted "entities" are numbers or common words rather than names of people or places, which further limits how much name pre-conditioning can help.

**Entities corrected or helped by context**

- `us_en_20201117_0884` — **Reference:** “missouri representative huffman representative thompson representative lamalfa from california”. **No-context prediction:** “of missouri representative huffman representative thompson representative la la mafa of california”. **Context prediction:** “missouri representative huffman representative thompson representative la lamalfa of california”. **Entities:** `Missouri, Representative Huffman, LaMalfa, California`. WER falls from 0.5556 to 0.2222: the surname is recovered, though other errors remain.
- `us_en_20171010_0356` — **Reference:** “of student loans out there nearly 900 billion of that 13 trillion”. **No-context prediction:** “of student loans out there nearly nine hundred billion of that one point three trillion”. **Context prediction:** “of student loans out there nearly 900 billion of that 13 trillion”. **Entities:** `Nearly $900 billion, $1.3 trillion`. WER falls from 0.4167 to 0.0.
- `us_en_20170112_1434` — **Reference:** “average income is around 17000 per capita inflation is 40”. **No-context prediction:** “average income around seventeen thousand dollars per capita inflation four point”. **Context prediction:** “average income around 17000 per capita inflation 40”. **Entities:** `around $17,000, 4.0`. WER falls from 0.6 to 0.2: the digits are recovered verbatim. This is one of the largest paired improvements (−0.4).
- `us_en_20250714_0461` — **Reference:** “s 1596 to rename the anahuac national wildlife refuge located in the state of texas as the jocelyn nungaray national wildlife refuge”. **No-context prediction:** “senate 1596 an act to rename the anahuac national wildlife refuge located in the state of texas as the jocelyn nungarrete national wildlife refuge”. **Context prediction:** “senate one thousand five hundred and ninety six an act to rename the anahuac national wildlife refuge located in the state of texas as the jocelyn nungaray national wildlife refuge”. **Entities:** `1596, the Anahuac National Wildlife Refuge, the State of Texas, the ``Jocelyn Nungaray National Wildlife Refuge''`. The surname is corrected, but expanding the number and adding words raises overall WER from 0.1818 to 0.4545.

**Persistent phonetic errors and regressions**

- `us_en_20170428_0404` — **Reference:** “ago washington got weaker they were able to get ahold of the doctor who was one of george washingtons best friends in the world dr craik”. **No-context prediction:** “and washington got weaker well they were able to get a hold of a doctor that was one of george washingtons best friends in the world doctor craik craik”. **Context prediction:** “and washington got weaker well they were able to get a hold of a doctor that was one of george washingtons best friends in the world doctor craik c r a i k”. **Entities:** `Washington, one, George Washington's, Craik`. The phonetic spelling of the surname still does not match the reference; WER rises from 0.3077 to 0.4615.
- `us_en_20220713_2240` — **Reference:** “377 378 379 380 381 and 382 printed in part a of house report 117405 offered by mr smith of washington”. **No-context prediction:** “377 378 379 380 381 and 382 printed in part a of house report number 117405 offered by mr smith of washington”. **Context prediction:** “377 378 379 380 381 house 117 smith washington”. **Entities:** `377, 378, 379, 380, 381, 382, House, 117, Smith, Washington`. Context removes much of an otherwise nearly correct sentence: WER rises from 0.0476 to 0.6190.

**Outliers**

- `us_en_20180314_0345` has the short reference “for 5 minutes”. Without context, the model produces a long response beginning “well thank you mr speaker…” (WER 11.6667); with the `5 minutes` context, it prepends “for five minutes” but retains the long remainder (WER 12.3333). The short reference makes the WER extreme when the output is misaligned; context does not resolve the mismatch.
- `us_en_20211209_0522` also has WER 10.5 in both conditions: the reference is “the recognition”, while the much longer transcription begins “seek recognition designated by miss underwood…”. These are mismatches against the reference; without listening to the audio, they cannot be confidently attributed to model hallucination.

## Limitations

- **Oracle context:** entities are extracted from the reference transcript, not from audio or a deployable upstream NER. The numbers are an upper bound on this prompting strategy.
- **Scope:** only WorldSpeech `en_us` is evaluated.
- **NER model version:** `src/model.py` requests `en_core_web_trf` with an `en_core_web_sm` fallback, but the run did not record which model was installed. The saved results do not identify it.
- **Casing diagnostic unavailable:** spaCy relies on capitalization, but the CSV stores normalized lowercase labels, so the lab's uppercase-share diagnostic cannot be reproduced post hoc.
- **Entity quality:** some extracted "entities" are numbers or common words (`000`, `speaker`, `5 minutes`); entity type labels (PERSON/GPE/ORG) were not stored, so results cannot be broken down by entity type without re-running NER.
- **Metric sensitivity:** the lab6 normalizer removes case and punctuation, so spelling/casing variants are only partially visible; extreme WER values (up to 12.33) come from references of only a few words paired with much longer outputs.

## Reproducibility

Protocol (frozen before the run): `Qwen/Qwen3-ASR-1.7B-hf`, greedy decoding, `max_new_tokens=256`, language `en`, seed 42; WorldSpeech `en_us` `test`, non-empty transcript, `dnsmos_ovr >= 3.0`, duration 3–15 s; 1,000 IDs in `data/sample_ids.json`; mono 16 kHz audio; lab6 normalization and `jiwer` WER/CER. SHA-256 hashes of the frozen artifacts:

| File | SHA-256 |
|---|---|
| `configs/eval_config.yaml` | `b753e0bc7c47e498534ee84c850d2123f309abedb5b947759e3e186f04ed7a53` |
| `src/evaluate.py` | `d75ba7183bbee41eda9db3cb3e97bea4ccc3cd068c1a00210cd65b1998128070` |
| `src/model.py` | `2bf21f1a7e40cae590a08df858fc7ce491a59ea86d433526de33d7b27a75b1f5` |
| `src/metrics.py` | `e3fbed8a97e16f9d49876efb4f830428ef65fafd0d579fc06141f4f70a36f2b0` |
| `src/dataset.py` | `bfbe92c4101b0d41d0e8d2ec00043a1cbe3d2aaf812fd89b17689bee03c834d8` |
| `data/sample_ids.json` | `6dd567b1a1a86190183b8bb15a2edaf48ce60294b55eae289a1144686cff7de6` |

The subgroup, taxonomy, and yield diagnostics are reproducible with `python3 scripts/analyze_errors.py`, which reads only `results/step2_baseline/baseline_en_qwen3_asr/predictions.csv` and writes `results/step2_baseline/error_analysis.json`.

## Technical conclusions and next steps

Entity context modestly improves aggregate metrics and exact transcription, primarily by reducing substitutions of names and numbers. However, it can also cause substantial regressions and does not prevent phonetic errors, insertions, or outputs disproportionate to short references. It should not be treated as a guaranteed per-sample improvement.

For the entity-preconditioned fine-tuning phase:

1. Retain this paired evaluation as the baseline and evaluate the fine-tuned model using the same IDs, filters, and normalization.
2. Isolate the effect of fine-tuning from prompting with no-context and context ablations; compare oracle reference entities with entities from a source available at inference time.
3. Report results by entity type and frequency, duration, and reference length; measure corrected, preserved, and degraded mentions using structured entities rather than comma-delimited text.
4. Manually inspect large regressions and short references; record latency and the spaCy model used.

## Artifacts analyzed

- `results/step2_baseline/baseline_en_qwen3_asr/metrics_summary.json` — `samples: 1000` metadata and aggregate metrics.
- `results/step2_baseline/baseline_en_qwen3_asr/predictions.csv` — 1,000 paired predictions, entities, references, and per-sample WER/CER.
- `results/step2_baseline/error_analysis.json` — subgroup stats, NER yield, entity-count buckets, error-kind counts, ranked missed entities, and top improved/degraded items.
- `scripts/analyze_errors.py` — stdlib-only reproduction of the diagnostics (adapted from `mmai_06/03_evaluation_granite.ipynb` cell 9, `mmai_08/01_extract_problem_words.ipynb` cells 6/8, and `lab_06/lab06_asr_ner_eval.ipynb` cells 18–20).
- `configs/eval_config.yaml`, `src/dataset.py`, `src/model.py`, and `src/evaluate.py` — pipeline configuration and behavior.
