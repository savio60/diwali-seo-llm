# Diwali SEO × LLM Projects

Two portfolio projects:

| # | Project | Script | Output |
|---|---|---|---|
| 3 | Festive keyword intent map | `keyword_map.py` | Clustered keywords, intent labels, topical map, cluster plot |
| 5 | Diwali sale page optimizer | `page_optimizer.py` | 100-pt audit, LLM rewrites, FAQ + JSON-LD, before/after report |

---

## Setup (once)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...                  # Windows: set ANTHROPIC_API_KEY=...
# optional: export LLM_MODEL=claude-sonnet-5-5  (default: claude-haiku-5-5, cheapest)
```

LLM responses are cached in `.llm_cache/`, so re-running is free.

---

## Project 3 — Festive keyword intent map

**Goal:** turn ~1,000 raw Diwali keywords into a site architecture of pillar pages and cluster pages, each with an intent, a page format and a target keyword.

### Step 1 — Pick seed keywords
Edit `seeds.txt` (12 seeds included). Cover every theme: gifting, sweets, decor, rituals, sales, greetings, outfits.

### Step 2 — Expand via Google Autocomplete
```bash
python keyword_map.py collect --seeds seeds.txt --out data/keywords.csv
python keyword_map.py collect --seeds seeds.txt --hl hi --out data/keywords_hi.csv   # optional: Hindi
```
Each seed is expanded with `seed a…z` plus modifiers (`best`, `how to`, `under`, `near me`…). Expect 1,000–2,500 keywords. It takes ~5–10 min because of the polite 0.4s delay.

### Step 3 — Add search volumes (recommended)
In Google Keyword Planner → *Get search volume*, paste the keywords and set location to India. Export the results, then save as UTF-8 CSV with two columns:
```
keyword,volume
diwali gifts for employees,"1K – 10K"
```
Ranges like `1K – 10K`, `2.4K` and `1,300` are parsed automatically. Ahrefs or SEMrush exports work too, as long as you rename the columns.

### Step 4 — Cluster + label
```bash
python keyword_map.py map --in data/keywords.csv --volumes data/volumes.csv \
  --brand "Mumbai online sweets & gift hamper store" --out-dir output --viz
```
What happens:
1. **Embed:** `paraphrase-multilingual-MiniLM-L12-v2`, which handles English, Hindi and Hinglish.
2. **Cluster:** agglomerative, cosine distance ≤ 0.35. Clusters with fewer than 4 keywords attach to the nearest big cluster, or go to *Unclustered*.
3. **Label:** an LLM gives each cluster a name, theme, intent, page type, primary keyword, title, slug, content angle and an evergreen flag.
4. **Map:** clusters are grouped into theme pillars (`/diwali/gifting/` → cluster pages).

### Step 5 — Tune
| Symptom | Fix |
|---|---|
| Too many tiny clusters | `--threshold 0.45` |
| Unrelated keywords lumped together | `--threshold 0.25` |
| Too many "Unclustered" | `--min-size 3` |

### Step 6 — Outputs (`output/`)
- `topical_map.md` — the deliverable: pillars → pages table
- `clusters.csv` — one row per page to create
- `keywords_labeled.csv` — every keyword with its cluster and intent
- `topical_map.json` — machine-readable map
- `clusters_viz.html` — interactive t-SNE plot (screenshot it for your portfolio)

### Step 7 — Validate (makes the project credible)
Hand-label 100 random keywords with intent, then compare against the LLM labels and report accuracy. Spot-check 5 clusters by Googling the primary keyword: does the SERP format match the `page_type`?

---

## Project 5 — Diwali sale page optimizer

**Goal:** audit real Diwali sale pages, generate fixes with an LLM, and show a measurable before/after.

### Step 1 — Pick pages
Choose 5–10 Diwali or festive sale pages: D2C sweets, gifting, fashion, electronics. Put them in `competitors.txt`, one per line.

### Step 2 — Audit-only comparison (no API cost)
```bash
python page_optimizer.py --urls competitors.txt --keyword "diwali sale" --no-llm
```
The script checks `robots.txt` first and skips disallowed URLs. It writes `audit_output/comparison.csv`, ranking pages across 13 checks:

| Check | Pts |
|---|---|
| Title 30–60 chars / keyword in title | 10 / 10 |
| Meta 70–160 chars / keyword in meta | 10 / 5 |
| Single H1 / keyword in H1 | 10 / 5 |
| 300+ words | 10 |
| Direct-answer intro (40–90 words, keyword) | 10 |
| FAQ section | 10 |
| Any JSON-LD / sale-relevant schema | 5 / 5 |
| 90%+ image alt / canonical | 5 / 5 |

### Step 3 — If a page is blocked or JS-rendered
- JS-heavy: `pip install playwright && playwright install chromium`, then add `--render`.
- Blocked (403): open the page in Chrome, press Ctrl+S to save it, then run
  `python page_optimizer.py --file saved.html --url <original-url> --keyword "diwali sale"`

### Step 4 — Full optimization of one page
```bash
python page_optimizer.py --url https://brand.in/diwali-sale --keyword "diwali sale" \
  --brand "Brand" --sale-start 2026-10-20 --sale-end 2026-11-10
```
The LLM returns a rewritten title, meta and H1, a 50–70 word direct-answer intro (written to be quotable by AI Overviews), 5 FAQs, an H2 outline, internal link ideas and priority issues. It is instructed **not to invent prices or discounts**; anything unknown becomes a `[placeholder]`.

JSON-LD generated: `WebPage` + `FAQPage`, plus `SaleEvent` only if you pass real dates.

### Step 5 — Review the report
Open `audit_output/<page>/report.html`. It shows before vs projected-after scores per check, the paste-ready tags and JSON-LD, and the FAQ block. `result.json` has everything in machine-readable form.

### Step 6 — Validate
1. Paste the JSON-LD into validator.schema.org and Google's Rich Results Test.
2. Google limits FAQ rich results to authoritative government and health sites, so don't promise FAQ snippets. FAQs still help with People Also Ask and AI-answer extraction. Say this in your write-up; it shows you're current.
3. Mark the after-score as *projected*, since the changes weren't deployed.

### Step 7 — Present it
Write a one-page case study: comparison table → worst issues across the industry → before/after for one page → what you'd test next (CTR after the title change in Search Console).

---

## Combine for the portfolio
Use Project 3's `clusters.csv` → pick the "sales" cluster's primary keyword → run Project 5 on pages targeting it. Together they form a single story: research → architecture → on-page execution.

Suggested repo layout on GitHub: commit the code, `output/topical_map.md`, one `report.html` and screenshots. Add `.llm_cache/` and `data/` to `.gitignore`.

---

## Flagship — Diwali search demand forecaster (`forecaster.py`)

Turns Project 3's keyword clusters into a forecast of when each topic's search demand ramps, peaks and fades, then into a publishing calendar.

### Run the demo first (offline, ~1 min)
```bash
python forecaster.py demo                                             # synthetic inputs in demo/
python forecaster.py --root demo import-csv --dir demo/data/trends_csv
python forecaster.py --root demo all                                  # features -> backtest -> forecast -> calendar
```
Open `demo/output/report.html` in a browser.

### Run on real data
1. `output/clusters.csv` must exist (from `keyword_map.py map`).
2. Get 5 years of Google Trends data, India, weekly. Pick **one** route:
   - **pytrends:** `python forecaster.py trends --top 30`. Requests are cached in `data/trends_cache/`; on HTTP 429 it waits and retries. Rerun until it finishes.
   - **Manual export (more reliable):** on trends.google.com compare 5 terms (**always include `diwali gifts`** as one of them), set *India · Past 5 years*, click the download icon, and save each `multiTimeline.csv` into `data/trends_csv/`. Then run `python forecaster.py import-csv`.
3. `python forecaster.py all`

### Stages and outputs
| Command | Writes |
|---|---|
| `features` | `data/features.parquet`, `output/aligned_seasons.html` |
| `backtest` | `output/backtest_summary.md`, `backtest.html`, `feature_importance.html`, `best_method.json` |
| `forecast` | `output/forecast.csv` (uses the method that won the backtest) |
| `calendar` | `output/content_calendar.csv` |
| `report` | `output/report.html`: one-page dashboard (timeline, demand curves, accuracy, sortable table, light/dark) |

Options: `--test-season 2025`, `--season 2027`, `--lead-weeks 4`, `--anchor "diwali gifts"`.

The backtest compares LightGBM, a naive "same week last season" baseline and a blend, and the forecast uses whichever has the lowest WAPE. On the synthetic demo the naive baseline wins, because the demo repeats the same curve every year. Report whichever wins on real data honestly.

The Diwali dates at the top of `forecaster.py` must be verified against a panchang before you publish results.
