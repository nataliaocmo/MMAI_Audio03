# Qwen3-ASR Evaluation with Named-Entity Context — Full Filtered Pool (N = 2,894)

**Main evaluation report.** This document is the primary submission for the
paired baseline evaluation of `Qwen/Qwen3-ASR-1.7B-hf` on WorldSpeech
`en_us`: transcription with and without named-entity context, evaluated on
the complete quality-filtered test pool. The frozen seed-42 subset run
(N = 1,000) is documented as a secondary comparison in
[`evaluation_reports.md`](evaluation_reports.md).

## Executive summary

On all 2,894 quality-filtered WorldSpeech (`en_us`) test samples, adding
spaCy-extracted entities from the reference transcript reduced corpus WER
from 13.37% to 13.05% (−0.32 pp; −2.42% relative) and corpus CER from 8.85%
to 8.65% (−0.20 pp; −2.24% relative). The perfect-transcription rate (WER = 0,
our accuracy proxy) increased from 21.5% (623 samples) to 23.3% (674). This is
a small but consistent aggregate gain, not a universal improvement: per-sample
WER improved on 245 samples, was unchanged on 2,535, and worsened on 114. On
entity-bearing items the paired mean ΔWER is −0.0050 with a 95% interval of
[−0.0069, −0.0030]. The effect replicates the frozen 1,000-sample subset run
in direction and magnitude on a pool roughly three times larger. Because the
setup uses entities from the reference transcript, it measures oracle context
rather than a deployable NER+ASR system.

## Experimental setup

- **Model:** `Qwen/Qwen3-ASR-1.7B-hf`, English (`en`), with up to 256 new
  tokens; paired comparison with no prompt and with an entity prompt
  (greedy decoding).
- **Dataset:** `disco-eth/WorldSpeech`, `en_us` subset, `test` split,
  streamed. `metrics_summary.json` declares `samples: 2894`, and the CSV
  contains 2,894 prediction rows.
- **Selection and filters:** no sample limit — every test-split sample that
  passes the filters is used: non-empty transcript, `dnsmos_ovr >= 3.0`, and
  duration from 3 through 15 seconds inclusive. The resulting 2,894 IDs are
  frozen in `data/sample_ids_full.json` (seed 42 governs streaming shuffle
  order). Audio is converted to mono and resampled to 16 kHz; audio files are
  not stored.
- **NER and context:** `src/model.py` loads `en_core_web_trf` and falls back
  to `en_core_web_sm` if unavailable. It extracts unique entities in source
  order from the reference transcript and passes them as the second
  inference's prompt. The saved results do not identify which spaCy model was
  installed; context comes from the reference text, not the audio.
- **Evaluation:** lowercase normalization, punctuation removal, and whitespace
  collapsing (`lab6` normalizer); per-sample WER/CER and corpus metrics via
  `jiwer`. Error counts are based on word alignment.
- **Config and output:** `configs/eval_config_full.yaml`; results under
  `results/step2_baseline/baseline_en_qwen3_asr_full/`.

Dataset provenance, selection filters, and the Parquet schema are documented
in [`data/README.md`](../data/README.md).

## Subset (`N = 1,000`) vs. Full Filtered Pool (`N = 2,894`)

Applying all quality and duration filters—non-empty transcript,
`dnsmos_ovr >= 3.0`, and duration from 3 through 15 seconds inclusive—to the
WorldSpeech `en_us` test split yields 2,894 valid samples, listed in
`data/sample_ids_full.json`. The 1,000-sample evaluation is the seed-42 subset
frozen in `data/sample_ids.json`.

| Metric | Subset baseline (`N = 1,000`) | Subset entity context (`N = 1,000`) | Full-pool baseline (`N = 2,894`) | Full-pool entity context (`N = 2,894`) |
|---|---:|---:|---:|---:|
| Corpus WER | 12.7018% | 12.3226% | 13.37% | 13.05% |
| Mean per-row WER | 16.9639% | 16.5780% | 19.59% | 19.22% |
| Corpus CER | 8.1234% | 7.8509% | 8.85% | 8.65% |
| Perfect WER count | 222 (22.2%) | 235 (23.5%) | 623 (21.5%) | 674 (23.3%) |
| Substitutions | 1,225 | 1,117 | 3,638 | 3,392 |

The full-pool run confirms the same aggregate direction as the seed-42 subset:
entity context lowers corpus WER by 0.32 percentage points (vs. 0.38 pp in the
subset), lowers corpus CER by 0.20 pp (vs. 0.27 pp), and raises the perfect-WER
rate by 1.8 pp (vs. 1.3 pp). Absolute WER and CER are higher in the full pool
than in the subset, while the improvement from entity context is similar in
magnitude. This supports stability of the aggregate effect across the subset
and full filtered pool; it does not imply that individual samples consistently
improve or constitute a formal significance test.

### Differences between the two runs

Beyond the aggregate metrics above, the two runs differ in several
diagnostic details. Values for the subset run are from
[`evaluation_reports.md`](evaluation_reports.md).

| Aspect | Subset (N = 1,000) | Full pool (N = 2,894) | Reading |
|---|---|---|---|
| Baseline difficulty | Corpus WER 12.70%, mean per-row 16.96% | Corpus WER 13.37%, mean per-row 19.59% | The full pool is harder at baseline; the seed-42 subset is a slightly easier draw. |
| Entity-context gain (corpus WER) | −0.38 pp | −0.32 pp | Same direction, similar magnitude. |
| 95% CI of paired ΔWER (entity items) | [−0.0089, −0.0013] | [−0.0069, −0.0030] | Both exclude 0; the interval tightens with roughly 3× the items. |
| Dose–response (1 / 2 / 3 / 4+ entities) | +0.0005 / −0.0080 / −0.0095 / −0.0088 (not monotonic) | +0.0005 / −0.0046 / −0.0084 / −0.0118 (monotonic) | The "more entities help more" pattern is cleaner at full scale. |
| NER yield | 75.9% of items, Ø 2.28 entities | 75.0% of items, Ø 2.28 entities | Nearly identical; the ceiling on applicability is stable. |
| Changed rows | 133 of 1,000 (13.3%) | 359 of 2,894 (12.4%) | Similar intervention footprint. |
| Taxonomy of changed rows | `entity_substitution` 96 (72%), `other` 35 | `entity_substitution` 266 (74%), `other` 87 | Same dominance of entity-related substitutions. |
| No-entity pairs | 241, all identical | 723, all identical | Structural pattern holds: no change without an entity prompt. |
| Top regressions | `us_en_20180314_0345`, `us_en_20220713_2240` | the same two IDs | The failure modes reproduce sample-for-sample. |
| Code state | hashes in the subset report predate the `dataset.py`/`evaluate.py` updates | hashes reflect the current source tree | The two runs used slightly different loader code; see Limitations. |

**Takeaway:** the entity-context effect is quantitatively stable across both
selections — same direction, similar size, tighter uncertainty at scale, and
reproducible failure cases. The main differences are baseline difficulty
(higher in the full pool) and a cleaner dose–response pattern; neither
changes the qualitative conclusion.

## Quantitative results (No context vs. NER context)

| Metric | No context | NER context | Change |
|---|---:|---:|---:|
| Samples | 2,894 | 2,894 | — |
| Corpus WER | 0.133744 (13.37%) | 0.130507 (13.05%) | −0.003237 (−0.32 pp; −2.42% relative) |
| Mean WER | 0.195926 (19.59%) | 0.192203 (19.22%) | −0.003723 |
| Median WER | 0.095238 (9.5238%) | 0.090909 (9.0909%) | −0.004329 |
| Corpus CER | 0.088456 (8.85%) | 0.086472 (8.65%) | −0.001984 (−0.20 pp; −2.24% relative) |
| Mean CER | 0.148954 (14.90%) | 0.147000 (14.70%) | −0.001955 |
| Median CER | 0.048290 (4.8290%) | 0.046875 (4.6875%) | −0.001415 |
| `perfect_wer_ratio` | 0.2153 (623; 21.5%) | 0.2329 (674; 23.3%) | +0.0176 (+51 samples; +1.8 pp) |
| Substitutions | 3,638 | 3,392 | −246 |
| Deletions | 1,787 | 1,757 | −30 |
| Insertions | 4,450 | 4,487 | +37 |
| Hits (`hits`) | 68,410 | 68,686 | +276 |

The number of aligned reference words (`N`) is 73,835 in both conditions.
Overall, word errors (substitutions + deletions + insertions) decreased by
239, mainly because of fewer substitutions; insertions increased slightly. In
the paired CSV analysis, WER improved in 245/2,894 cases (8.5%), worsened in
114 (3.9%), and was unchanged in 2,535 (87.6%).

![Distribution of paired delta WER for the subset and full-pool runs](../results/figures/delta_wer_histogram.png)

*Figure 1: Paired per-sample ΔWER (context − no context) for both runs,
log-scaled counts. The mass at 0 (2,535 unchanged in the full pool, 867 in
the subset) shows that the aggregate gain comes from thin tails: WER
improved on 245 samples and worsened on 114 in the full pool. Context is
not a per-sample guarantee.*

![Per-sample outcome of entity context](../results/figures/outcome_breakdown.png)

*Figure 2: Share of samples improved, unchanged, and degraded by entity
context in each run. The outcome mix is stable (full pool: 8.5% improved,
3.9% degraded, 87.6% unchanged; subset: 8.8% / 4.5% / 86.7%), confirming
that the full-pool run did not change the risk profile.*

## Effect by context availability (NER diagnostic)

The aggregate numbers mix items that received an entity prompt with items
that received none. Following the lab's grouped diagnostic, the paired CSV
was split on the non-empty `entities` column:

| Group | n | Mean WER no → with ctx | Δ WER | Mean CER no → with ctx | Perfect (WER = 0) | Improved / degraded / unchanged |
|---|---:|---:|---:|---:|---:|---:|
| All items | 2,894 | 0.1959 → 0.1922 | −0.0037 | 0.1490 → 0.1470 | 623 → 674 | 245 / 114 / 2,535 |
| ≥1 entity | 2,171 (75.0%) | 0.1551 → 0.1501 | **−0.0050** | 0.1120 → 0.1094 | 424 → 475 | 245 / 114 / 1,812 |
| No entity | 723 (25.0%) | 0.3186 → 0.3186 | 0.0000 | 0.2599 → 0.2599 | 199 → 199 | 0 / 0 / 723 |

All 723 no-entity prediction pairs are identical: `extract_entities()`
returns `None` and both conditions call the model with `prompt=None`. Every
improvement and degradation therefore occurs in the entity-bearing 75.0% of
the pool, and the all-items mean dilutes the intervention effect by roughly a
quarter. On the entity subset, the paired mean ΔWER is −0.0050 with a
normal-approximation 95% interval of [−0.0069, −0.0030]; the median ΔWER is
0, so the gain is an average effect, not a per-item guarantee. The
entity-bearing items are also easier at baseline (15.51% vs. 31.86% WER),
most likely because longer, more formal utterances both contain more names
and transcribe better; the subgroup comparison is therefore descriptive, not
causal.

**NER yield:** 75.0% of references yield at least one entity (mean 2.28
entities per entity-bearing item, 1.71 across all items) — nearly identical
to the subset run (75.9%, 2.28, 1.73). This is the ceiling for how often
entity pre-conditioning can be applied at all; in practice only 359 of 2,171
entity-bearing items (16.5%) changed at all.

A dose–response breakdown shows that the benefit is concentrated in items
with multiple entities, and the pattern is cleaner than in the subset run:

| Entities in prompt | n | Mean Δ WER | Items with changed WER |
|---|---:|---:|---:|
| 1 | 820 | +0.0005 | 55 |
| 2 | 603 | −0.0046 | 93 |
| 3 | 367 | −0.0084 | 87 |
| 4+ | 381 | −0.0118 | 124 |

The mean ΔWER decreases monotonically with the number of entities in the
prompt, from neutral at one entity to −1.2 pp at four or more. The lab's
casing diagnostic (uppercase share of labels) cannot be reconstructed because
the CSV stores normalized lowercase labels.

![Mean paired delta WER by entity count for both runs](../results/figures/dose_response.png)

*Figure 3: Mean paired ΔWER by number of entities in the prompt. The full
pool (red) decreases monotonically, while the subset (blue) turns upward at
4+ entities; the larger sample resolves the pattern the subset could not.*

## Error analysis and examples

The following text and error values are normalized as they appear in
`predictions.csv`. Full data:
`results/step2_baseline/baseline_en_qwen3_asr_full/error_analysis.json`.

**Common error kinds.** Applying the lab's entity-containment test (an entity
counts as recognized only when every word of it appears in the prediction) to
the 359 rows whose WER changed gives: `entity_substitution` 266 rows,
`other` 87, `number_format` 4, `short_reference_mismatch` 1,
`hallucination_or_overgeneration` 1. The categories are heuristic and
assigned in that priority order; a row counted as `entity_substitution` may
have been corrected *or* broken by the context. The proportions match the
subset run (96/35/1/1/0 of 133 changed rows), so the changed rows remain
dominated by entity-related substitutions. The most frequently missed
entities include `speaker` (48 rows), `000` (44), `5 minutes` (16), `chair`
(14), `nation` (11), `1` (11), `america` (10), and `6` (9). As in the subset,
several extracted "entities" are numbers or common words rather than names of
people or places, which further limits how much name pre-conditioning can
help.

**Entities corrected or helped by context**

- `us_en_20220209_0886` (ΔWER −0.8182) — **Reference:** “230plus years 115
  persons nominated and approved to the supreme court”. **No-context
  prediction:** “two hundred and thirty plus years one hundred and fifteen
  persons nominated and approved to the supreme court”. **Context
  prediction:** “230plus years 115 persons nominated and approved to the
  supreme court”. **Entities:** `230-plus years, 115, the Supreme Court`.
  WER falls from 0.8182 to 0.0: with the entity prompt the model emits the
  digits verbatim and matches the reference exactly — the largest paired
  improvement in the pool.
- `us_en_20250115_0458` (ΔWER −0.5) — **Reference:** “matthew tenedorio
  hubert gauthreaux edward pettifer”. **No-context prediction:** “dido
  matthew tendario hubert gotro edward pettifer”. **Context prediction:**
  “matthew tenedorio hubert gauthreaux edward pettifer”. **Entities:**
  `Matthew Tenedorio, Hubert Gauthreaux, Edward Pettifer`. WER falls from
  0.5 to 0.0: all three surnames are recovered and the spurious leading word
  disappears.
- `us_en_20210203_0955` (ΔWER −0.4) — **Reference:** “january 4 2021 the
  chair recognizes the gentleman from arizona mr schweikert for 30 minutes”.
  **No-context prediction:** “january four twenty twenty one the chair
  recognizes the gentleman from arizona mr schweiker for thirty minutes”.
  **Context prediction:** “january 4 2021 the chair recognizes the gentleman
  from arizona mr schweikert for 30 minutes”. **Entities:** `January 4,
  2021, Chair, Arizona, Schweikert, 30 minutes`. WER falls from 0.4 to 0.0:
  the digit forms and the surname are recovered verbatim.
- `us_en_20170112_1434` (ΔWER −0.4) — also a top improvement in the subset
  run. **Reference:** “average income is around 17000 per capita inflation is
  40”. **No-context prediction:** “average income around seventeen thousand
  dollars per capita inflation four point”. **Context prediction:** “average
  income around 17000 per capita inflation 40”. **Entities:** `around
  $17,000, 4.0`. WER falls from 0.6 to 0.2: the digits are recovered
  verbatim.

**Persistent phonetic errors and regressions**

- `us_en_20180314_0345` (ΔWER +0.6667) — the strongest regression in both
  runs. **Reference:** “for 5 minutes”. **No-context prediction:** “well
  thank you mr speaker and i thank the gentleman for yielding i thought we
  were here to debate a rule on the regulation a improvement act as much as i
  also want to do things”. **Context prediction:** “for five minutes well
  thank you mr speaker and i thank the gentleman for yielding i thought we
  were here to debate a rule on the regulation a improvement act as much as i
  also want to do things”. **Entities:** `5 minutes`. WER rises from 11.6667
  to 12.3333: the two-word reference paired with the long misaligned output
  makes WER extreme, and the context only prepends “for five minutes” to the
  remainder.
- `us_en_20220713_2240` (ΔWER +0.5714) — also a top regression in the subset.
  **Reference:** “377 378 379 380 381 and 382 printed in part a of house
  report 117405 offered by mr smith of washington”. **No-context prediction:**
  “377 378 379 380 381 and 382 printed in part a of house report number
  117405 offered by mr smith of washington”. **Context prediction:** “377 378
  379 380 381 house 117 smith washington”. **Entities:** `377, 378, 379, 380,
  381, 382, House, 117, Smith, Washington`. WER rises from 0.0476 to 0.6190:
  over-prompting with ten numeric/name entities collapses an almost-correct
  transcription.
- `us_en_20250714_0461` (ΔWER +0.2727) — **Reference:** “s 1596 to rename the
  anahuac national wildlife refuge located in the state of texas as the
  jocelyn nungaray national wildlife refuge”. **No-context prediction:**
  “senate 1596 an act to rename the anahuac national wildlife refuge located
  in the state of texas as the jocelyn nungarrete national wildlife refuge”.
  **Context prediction:** “senate one thousand five hundred and ninety six an
  act to rename the anahuac national wildlife refuge located in the state of
  texas as the jocelyn nungaray national wildlife refuge”. **Entities:**
  `1596, the Anahuac National Wildlife Refuge, the State of Texas, the
  ``Jocelyn Nungaray National Wildlife Refuge''`. WER rises from 0.1818 to
  0.4545: the surname is corrected, but expanding the number adds words and
  breaks the alignment — the same failure mode as in the subset.
- `us_en_20230726_0121` (ΔWER +0.2258) — **Reference:** “the first baptist
  church in hinesville becoming a deacon and singing in the choir for over 50
  years he is preceded by his loving wife of 66 years jacqueline waters
  dixon”. **No-context prediction:** “first baptist church of hinesville
  becoming a deacon and singing in the choir for over fifty years he is
  preceded by his loving wife of sixtysix years jacqueline waters dixon”.
  **Context prediction:** “the first baptist church of hinesville over 50
  years 66 years jacqueline waters dixon becoming a deacon and singing in the
  choir for over 50 years he is preceded is preceded by his loving wife of 66
  years jacqueline waters dixon”. **Entities:** `the First Baptist Church,
  Hinesville, over 50 years, 66 years, Jacqueline Waters Dixon`. WER rises
  from 0.1290 to 0.3548: the injected entities cause reordering, duplication,
  and insertions in an otherwise nearly correct transcription.

**Outliers**

- `us_en_20180314_0345` and `us_en_20211209_0522` (WER 10.5 in both
  conditions in the subset run) illustrate the short-reference failure mode;
  without listening to the audio, extreme WER values cannot be confidently
  attributed to model hallucination.

## Limitations

- **Oracle context:** entities are extracted from the reference transcript,
  not from audio or a deployable upstream NER. The numbers are an upper bound
  on this prompting strategy.
- **Scope:** only WorldSpeech `en_us` is evaluated.
- **NER model version:** `src/model.py` requests `en_core_web_trf` with an
  `en_core_web_sm` fallback, but the run did not record which model was
  installed. The saved results do not identify it.
- **Casing diagnostic unavailable:** spaCy relies on capitalization, but the
  CSV stores normalized lowercase labels, so the lab's uppercase-share
  diagnostic cannot be reproduced post hoc.
- **Entity quality:** some extracted "entities" are numbers or common words
  (`speaker`, `000`, `5 minutes`); entity type labels (PERSON/GPE/ORG) were
  not stored, so results cannot be broken down by entity type without
  re-running NER.
- **Metric sensitivity:** the lab6 normalizer removes case and punctuation,
  so spelling/casing variants are only partially visible; extreme WER values
  come from references of only a few words paired with much longer outputs.
- **No formal significance test:** the 95% intervals are normal
  approximations of the paired per-sample ΔWER; corpus-level metrics are not
  accompanied by intervals.
- **Code drift vs. subset run:** this run was produced after `src/dataset.py`
  and `src/evaluate.py` were updated (optional torchaudio with NumPy
  resampling fallback; `--max-samples` fix). The subset-run hashes in
  [`evaluation_reports.md`](evaluation_reports.md#reproducibility) therefore
  no longer match the current source tree; the hashes below reflect the code
  as of this run.
- **Single baseline:** this is the step-2 baseline only; no fine-tuned model
  is compared yet.

## Reproducibility

Protocol (as configured in `configs/eval_config_full.yaml`):
`Qwen/Qwen3-ASR-1.7B-hf`, greedy decoding, `max_new_tokens=256`, language
`en`, seed 42; WorldSpeech `en_us` `test`, streaming; non-empty transcript,
`dnsmos_ovr >= 3.0`, duration 3–15 s; all 2,894 valid IDs frozen in
`data/sample_ids_full.json`; mono 16 kHz audio; lab6 normalization and
`jiwer` WER/CER. SHA-256 hashes of the artifacts and code as of this run:

| File | SHA-256 |
|---|---|
| `configs/eval_config_full.yaml` | `1d2284324962b25053b6f328cf3f3b1d0b4d393181073b0970d9a5f63853fda0` |
| `data/sample_ids_full.json` | `9c9ae5817b6de814eb135912e49d7f91055b7debee3a2e6ca439ed8596201aaf` |
| `src/evaluate.py` | `16e696d324bc0fe92e6c964150084c18451e84b584fed568cec81d4157e6915a` |
| `src/model.py` | `2bf21f1a7e40cae590a08df858fc7ce491a59ea86d433526de33d7b27a75b1f5` |
| `src/metrics.py` | `e3fbed8a97e16f9d49876efb4f830428ef65fafd0d579fc06141f4f70a36f2b0` |
| `src/dataset.py` | `db71b7f32fad52574b9ba7b32ca8e04e063a9bc6084e4771cdbc8d95dabda5f6` |
| `results/step2_baseline/baseline_en_qwen3_asr_full/predictions.csv` | `a06f12ef471cb606c6a57da94e197d915834f9706d39df63bb04705f596cab34` |
| `results/step2_baseline/baseline_en_qwen3_asr_full/metrics_summary.json` | `463eeb668a2af199ddb1b6016eddb2507c4a99f3396a9931654eb4863634a4d3` |
| `results/step2_baseline/baseline_en_qwen3_asr_full/error_analysis.json` | `67d1c1262ea8a4bb821e1cae68b5b57b3392fa26e1dda85b5f7ff0a6cc0172e0` |

The subgroup, taxonomy, and yield diagnostics are reproducible with:

```bash
python3 scripts/analyze_errors.py \
  --input results/step2_baseline/baseline_en_qwen3_asr_full/predictions.csv \
  --output results/step2_baseline/baseline_en_qwen3_asr_full/error_analysis.json
```

## Technical conclusions and next steps

Entity context modestly improves aggregate metrics and exact transcription,
primarily by reducing substitutions of names and numbers, and the effect is
stable across the frozen subset and the full filtered pool. However, it can
also cause substantial regressions and does not prevent phonetic errors,
insertions, or outputs disproportionate to short references. It should not be
treated as a guaranteed per-sample improvement.

For the entity-preconditioned fine-tuning phase:

1. Retain this paired evaluation as the baseline and evaluate the fine-tuned
   model using the same IDs (`data/sample_ids_full.json`), filters, and
   normalization.
2. Isolate the effect of fine-tuning from prompting with no-context and
   context ablations; compare oracle reference entities with entities from a
   source available at inference time.
3. Report results by entity type and frequency, duration, and reference
   length; measure corrected, preserved, and degraded mentions using
   structured entities rather than comma-delimited text.
4. Manually inspect large regressions and short references; record latency
   and the spaCy model used.

## Artifacts analyzed

- `results/step2_baseline/baseline_en_qwen3_asr_full/metrics_summary.json` —
  `samples: 2894` metadata and aggregate metrics for both conditions.
- `results/step2_baseline/baseline_en_qwen3_asr_full/predictions.csv` —
  2,894 paired predictions, entities, references, and per-sample WER/CER.
- `results/step2_baseline/baseline_en_qwen3_asr_full/error_analysis.json` —
  subgroup stats, NER yield, entity-count buckets, error-kind counts, ranked
  missed entities, and top improved/degraded items.
- `scripts/analyze_errors.py` — stdlib-only reproduction of the diagnostics
  (adapted from `mmai_06/03_evaluation_granite.ipynb` cell 9,
  `mmai_08/01_extract_problem_words.ipynb` cells 6/8, and
  `lab_06/lab06_asr_ner_eval.ipynb` cells 18–20).
- `configs/eval_config_full.yaml`, `src/dataset.py`, `src/model.py`, and
  `src/evaluate.py` — pipeline configuration and behavior.
- `results/step2_baseline/baseline_en_qwen3_asr/` and
  `data/sample_ids.json` — frozen subset run used for the comparison table.

## Submission PDFs

The submission package under `results/submission_full/` mirrors the subset
package in `results/submission/` and is rendered from the artifacts above:

- `evaluation_results.pdf` — this report
  (`docs/evaluation_report_full_pool.md`), rendered with
  `scripts/render_report_pdf.py --report docs/evaluation_report_full_pool.md`
- `appendix_a_changed_samples.pdf` — all 359 samples whose WER changed, with
  delta WER, entities, reference, and both predictions
  (`scripts/render_appendices.py --run full`)
- `appendix_b_error_diagnostics.pdf` — subgroup statistics, NER yield,
  entity-count buckets, error kinds, and the most frequently missed entities
