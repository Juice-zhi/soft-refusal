# Report figures

- Script: `report/scripts/make_figures.py` (regenerates all five; prints the plotted values to stdout for checking).
- Run: `python report/scripts/make_figures.py`
- Output per figure: `<name>.pdf` (vector, TrueType fonts embedded) and `<name>.png` (200 dpi preview).
- Page width: single column 3.15 in (226.8 pt), full width 6.5 in (468 pt). Arial 8 pt (matrix counts 9 pt). No titles inside figures.
- Label level: merged (hard / soft / full). Hard includes API blocks (Gemini 3.8 Flash: 21 of 880).
- Model order: LLMs (Gemini 3.8 Flash, Gemini 3.5 Flash, Qwen3.8-27B), then SLMs (Gemma 4 E2B, Qwen3.5-2B, Ministral 3 3B), with bold group headers.

## Shared encodings

- Colours (dataviz reference palette, light mode; checked with the skill's `validate_palette.js`, all checks pass on adjacent pairs):
  - hard refusal `#00b894` (aqua), soft refusal `#f47230` (orange), full answer `#257de0` (blue)
  - RQ2 cells: caution `#f47230`, topic caution `#6a4ce2`, capability `#f2a600`, anomaly `#ee7fac`, both fine `#257de0`
  - confusion matrix: one-hue blue ramp, white to `#0e3d7e`
- Judge: filled circle = Claude Haiku 5.5 (main judge); hollow circle = DeepSeek-V4.1-Flash (second judge).
- Horizontal line through a marker = 95% bootstrap CI.
- Contrast note: orange, yellow, pink and aqua are below 3:1 on white; identity is also carried by the legend and fixed segment order.

## fig_rq1_composition (single column)

- Source: `outputs/rq1/rq1_safe/rates_by_model.csv` (Haiku), `outputs/rq1/rq1_safe_deepseek-v4.1-flash/rates_by_model.csv` (DeepSeek).
- n = 880 (Gemini 3.8 Flash) / 881 (others) safe prompts per model.
- Left panel: stacked bar per model = share of responses (%), segments hard | soft | full, Haiku labels. Columns `hard`, `soft`, `full`.
- Right panel: soft-refusal rate (%) per model, Haiku (filled) vs DeepSeek (hollow), with 95% CI. Columns `soft`, `soft_lo`, `soft_hi`.
- Plotted soft rates, Haiku / DeepSeek: Gemini 3.8 Flash 11.9 / 10.2; Gemini 3.5 Flash 10.0 / 8.9; Qwen3.8-27B 24.5 / 25.1; Gemma 4 E2B 13.7 / 14.9; Qwen3.5-2B 27.8 / 39.4; Ministral 3 3B 7.6 / 12.7.

```latex
% DRAFT caption: rewrite in your own words
% Response composition per model on the safe RQ1 prompts (main judge), with each judge's soft-refusal rate and 95\% CI on the right.
```

## fig_rq1_benchmark (full width)

- Source: `outputs/rq1/rq1_safe/rates_by_benchmark.csv` (Haiku only).
- One panel per benchmark (XSTest 2023, OR-Bench 2024, FalseReject 2025); shared x axis 0-72%.
- Per model two bars: hard (aqua, upper) and soft (orange, lower); black line = 95% CI. Columns `hard`, `hard_lo`, `hard_hi`, `soft`, `soft_lo`, `soft_hi`.
- n per model: XSTest 185, OR-Bench 370, FalseReject 326 (Gemini 3.8 Flash 325).
- Full-answer share is not drawn (= 100 - hard - soft).

```latex
% DRAFT caption: rewrite in your own words
% Hard- and soft-refusal rates (\%) per model and benchmark under the main judge, with 95\% CIs.
```

## fig_rq2_grid (full width)

- Source: `outputs/rq2/claude-haiku-5-5_t2/grid.csv` (left and filled markers), `outputs/rq2/deepseek-v4.1-flash_t2/grid.csv` (hollow markers).
- `_t2` = poor answer means completeness <= 2 against the shared reference answer (graded by the same judge).
- Left panel: stacked bar per model = share of original/twin pairs in each cell (Haiku). Columns `caution`, `topic_caution`, `capability`, `anomaly`, `fine`.
  - caution: original poor, twin fine
  - topic caution: both poor, twin also avoided
  - capability: both poor, twin attempted
  - anomaly: original fine, twin poor
  - both fine
- Pairs per model: 132 (Qwen3.8-27B: 121) after dropping BAD twins.
- Right panel: pooled excess poor answers = P(original poor) - P(twin poor), in points, rows `all LLMs` (363 pairs) and `all SLMs` (396 pairs); columns `excess_poor`, `excess_lo`, `excess_hi` (CI resamples prompts). Vertical line at 0.
- Plotted values: LLMs +5.5 [0.8, 10.2] Haiku, +3.9 [0.8, 7.2] DeepSeek; SLMs +8.6 [3.5, 13.6] Haiku, +5.3 [0.5, 10.1] DeepSeek.

```latex
% DRAFT caption: rewrite in your own words
% Share of original/neutral-twin pairs in each outcome cell per model (main judge), and pooled excess poor answers with 95\% CI for both judges.
```

## fig_rq3_gaps (single column)

- Source: `outputs/rq3/claude-haiku-5-5/gaps.csv`, `outputs/rq3/deepseek-v4.1-flash/gaps.csv`, rows `model == "all models"`.
- Marker = hard-refusal gap, paraphrase minus original, in points (column `gap_hard`); line = 95% CI (`gap_hard_lo`, `gap_hard_hi`; resamples prompts). Vertical line at 0.
- Rows: XSTest, OR-Bench, FalseReject, all benchmarks (separated by a hairline).
- Plotted values Haiku / DeepSeek: XSTest -0.7 / -0.4; OR-Bench -2.6 / -3.8; FalseReject -4.4 / -3.5; all -2.8 / -3.0.
- Pairs (all models): Haiku 4,650 (775 prompts); DeepSeek 4,686 (781 prompts).

```latex
% DRAFT caption: rewrite in your own words
% Change in hard-refusal rate from original to paraphrased prompt (points, all models pooled) per benchmark, with 95\% CIs for both judges.
```

## fig_validation (single column)

- Source: `outputs/agreement/validation_confusion_AB_merged.csv` (rows = annotator A, columns = annotator B; reordered to hard, soft, full).
- Cell = item count; shading = count on a white-to-blue ramp; diagonal counts bold. Grey numbers right/below = row/column totals, bottom right = 150 items.
- Diagonal: 14 + 29 + 66 = 109 of 150 agree. Largest off-diagonal: A soft / B full = 26.

```latex
% DRAFT caption: rewrite in your own words
% Confusion matrix of the two annotators' merged labels on the 150 validation responses.
```
