#!/usr/bin/env python3
"""
Diwali Search Demand Forecaster -> SEO content calendar.

Stages (each reads the previous stage's file, so any stage can be re-run alone):

  trends      pull Google Trends via pytrends (anchor-scaled)       -> data/trends.parquet
  import-csv  OR import manual Trends CSV exports instead            -> data/trends.parquet
  features    align weeks to Diwali, add last-season features       -> data/features.parquet
  backtest    LightGBM vs naive baseline on a held-out season        -> output/backtest_*.{md,csv,html}
  forecast    retrain on all seasons, forecast next season           -> output/forecast.csv
  calendar    SEO metrics + publish/refresh dates                    -> output/content_calendar.csv
  report      one-page dashboard of everything above                 -> output/report.html
  all         features -> backtest -> forecast -> calendar -> report
  demo        write synthetic inputs under ./demo so you can test everything offline

Examples
  python forecaster.py demo
  python forecaster.py --root demo import-csv --dir demo/data/trends_csv
  python forecaster.py --root demo all

  python forecaster.py trends --top 30            # real data (slow; cached; rate-limited)
  python forecaster.py all
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Lakshmi Puja dates. VERIFY against a panchang source before publishing; regions can differ by a day.
DIWALI = pd.to_datetime([
    "2020-11-14", "2021-11-04", "2022-10-24", "2023-11-12", "2024-10-31",
    "2025-10-20", "2026-11-08", "2027-10-29",
])

FEATURES = ["rel_week", "proximity", "month", "last_season", "last_season_avg3",
            "last_season_peak", "theme", "intent", "keyword"]
CATEGORICAL = ["theme", "intent", "keyword"]
BLEND_W = 0.3   # share of the LightGBM prediction in the blend
INTENT_W = {"transactional": 1.0, "commercial": 0.8, "informational": 0.5, "navigational": 0.3}

ROOT = Path(".")


def p(*parts):
    """Path inside the project root; creates the parent folder."""
    path = ROOT.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_clusters(top=None):
    path = p("output", "clusters.csv")
    if not path.exists():
        sys.exit(f"Missing {path}. Run keyword_map.py first (or `python forecaster.py demo`).")
    c = pd.read_csv(path)
    c = c[(c["cluster_id"] != -1) & c["primary_keyword"].notna()].copy()
    c["primary_keyword"] = c["primary_keyword"].str.lower().str.strip()
    c = c.drop_duplicates("primary_keyword")
    if "total_volume" not in c or c["total_volume"].fillna(0).sum() == 0:
        c["total_volume"] = np.nan
    sort_col = "total_volume" if c["total_volume"].notna().any() else "n_keywords"
    c = c.sort_values(sort_col, ascending=False)
    return c.head(top) if top else c


# ============================================================ stage: trends (pytrends)
def _fetch_batch(pt, terms, timeframe, geo):
    key = hashlib.md5(json.dumps([terms, timeframe, geo]).encode()).hexdigest()
    f = p("data", "trends_cache", f"{key}.json")
    if f.exists():
        return pd.read_json(f, orient="split")
    for attempt in range(5):
        try:
            pt.build_payload(terms, timeframe=timeframe, geo=geo)
            df = pt.interest_over_time()
            break
        except Exception as e:  # 429s are common
            wait = 60 * (attempt + 1)
            print(f"  ! {terms}: {e} -> sleeping {wait}s", file=sys.stderr)
            time.sleep(wait)
    else:
        raise RuntimeError(f"Trends kept failing for {terms}")
    if df.empty:
        raise RuntimeError(f"Trends returned no data for {terms}")
    df = df.drop(columns="isPartial", errors="ignore")
    df.to_json(f, orient="split", date_format="iso")
    time.sleep(20)
    return df


def scale_batches(batches, anchor):
    """Each batch is 0-100 relative to itself. Rescale so the anchor term matches batch 1."""
    ref = None
    out = []
    for df in batches:
        df = df.copy()
        df.index = pd.to_datetime(df.index)
        if anchor not in df:
            raise ValueError(f"Anchor '{anchor}' missing from a batch: {list(df.columns)}")
        if ref is None:
            ref = df[anchor]
            out.append(df)
            continue
        common = ref.index.intersection(df.index)
        denom = df.loc[common, anchor].mean()
        scale = ref.loc[common].mean() / denom if denom > 0 else 1.0
        out.append(df.drop(columns=anchor) * scale)
    wide = pd.concat(out, axis=1)
    wide = wide.loc[:, ~wide.columns.duplicated()]
    long = (wide.rename_axis("date").reset_index()
                .melt(id_vars="date", var_name="keyword", value_name="interest"))
    long["keyword"] = long["keyword"].str.lower().str.strip()
    return long.dropna(subset=["interest"])


def cmd_trends(args):
    from pytrends.request import TrendReq

    clusters = load_clusters(args.top)
    anchor = args.anchor.lower()
    kws = [k for k in clusters["primary_keyword"] if k != anchor]
    pt = TrendReq(hl="en-IN", tz=330)
    batches = []
    for i in range(0, len(kws), 4):
        terms = [anchor] + kws[i:i + 4]
        print(f"batch {i // 4 + 1}/{(len(kws) + 3) // 4}: {terms[1:]}")
        batches.append(_fetch_batch(pt, terms, args.timeframe, args.geo))
    long = scale_batches(batches, anchor)
    long.to_parquet(p("data", "trends.parquet"), index=False)
    print(f"Saved {long['keyword'].nunique()} keywords x {long['date'].nunique()} weeks")


# ============================================================ stage: import-csv (manual exports)
def read_trends_csv(path):
    """Parse a trends.google.com 'multiTimeline.csv' export (header lines, '<1' values, ': (India)')."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    start = next(i for i, l in enumerate(lines) if re.match(r"^(Week|Day|Month|Time)\b", l, re.I))
    from io import StringIO
    df = pd.read_csv(StringIO("\n".join(lines[start:])))
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"])
    df.columns = ["date"] + [re.sub(r":\s*\(.*\)$", "", c).strip().lower() for c in df.columns[1:]]
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace("<1", "0.5", regex=False), errors="coerce")
    return df.set_index("date")


def cmd_import_csv(args):
    files = sorted(Path(args.dir).glob("*.csv"))
    if not files:
        sys.exit(f"No CSV files in {args.dir}")
    batches = [read_trends_csv(f) for f in files]
    anchor = args.anchor.lower()
    first = [b for b in batches if anchor in b]
    if len(first) != len(batches):
        sys.exit(f"Every export must include the anchor term '{anchor}' as one of its 5 terms.")
    long = scale_batches(batches, anchor)
    long.to_parquet(p("data", "trends.parquet"), index=False)
    print(f"Imported {len(files)} files -> {long['keyword'].nunique()} keywords, "
          f"{long['date'].nunique()} weeks")


# ============================================================ stage: features
def add_diwali_features(df):
    df = df.copy()
    d = df["date"].to_numpy(dtype="datetime64[ns]")[:, None]
    diffs = ((d - DIWALI.to_numpy(dtype="datetime64[ns]")[None, :]) / np.timedelta64(1, "D")).astype(int)
    nearest = np.abs(diffs).argmin(axis=1)
    days = diffs[np.arange(len(df)), nearest]
    df["season"] = DIWALI.year.to_numpy()[nearest]
    df["days_to_diwali"] = days
    df["rel_week"] = np.floor(days / 7).astype(int)
    df["proximity"] = np.exp(-(days.astype(float) ** 2) / (2 * 14 ** 2))
    df["month"] = df["date"].dt.month
    return df


def add_last_season(df, hist):
    """Attach last season's normalised interest at the same rel_week (and +-1 week average)."""
    prev = hist[["keyword", "season", "rel_week", "y"]].drop_duplicates(["keyword", "season", "rel_week"])
    prev = prev.assign(season=prev["season"] + 1)
    same = prev.rename(columns={"y": "last_season"})
    df = df.merge(same, on=["keyword", "season", "rel_week"], how="left")

    shifted = [prev.assign(rel_week=prev["rel_week"] + s) for s in (-1, 0, 1)]
    avg3 = (pd.concat(shifted).groupby(["keyword", "season", "rel_week"], as_index=False)["y"].mean()
              .rename(columns={"y": "last_season_avg3"}))
    df = df.merge(avg3, on=["keyword", "season", "rel_week"], how="left")

    peak = (hist.groupby(["keyword", "season"], as_index=False)["y"].max()
                .assign(season=lambda x: x["season"] + 1)
                .rename(columns={"y": "last_season_peak"}))
    return df.merge(peak, on=["keyword", "season"], how="left")


def attach_clusters(df, clusters):
    meta = clusters[["primary_keyword", "theme", "intent"]].rename(columns={"primary_keyword": "keyword"})
    df = df.merge(meta, on="keyword", how="left")
    df["theme"] = df["theme"].fillna("other")
    df["intent"] = df["intent"].fillna("informational")
    return df


def cmd_features(args):
    trends = pd.read_parquet(p("data", "trends.parquet"))
    trends["date"] = pd.to_datetime(trends["date"])
    # Normalise each keyword to its own 0-100 scale: the model learns SHAPE; volume supplies size later.
    kw_max = trends.groupby("keyword")["interest"].transform("max").replace(0, np.nan)
    trends["y"] = (trends["interest"] / kw_max * 100).fillna(0)
    df = add_diwali_features(trends)
    df = add_last_season(df, df)
    df = attach_clusters(df, load_clusters())
    df.to_parquet(p("data", "features.parquet"), index=False)
    print(f"features: {len(df):,} rows, seasons {sorted(int(x) for x in df['season'].unique())}")
    _chart_aligned(df)


def _chart_aligned(df):
    import plotly.express as px
    top = df.groupby("keyword")["interest"].max().nlargest(4).index
    sub = df[df["keyword"].isin(top) & df["rel_week"].between(-16, 8)]
    fig = px.line(sub, x="rel_week", y="y", color="season", facet_col="keyword", facet_col_wrap=2,
                  title="Seasons aligned to Diwali (rel_week 0 = Diwali week)",
                  labels={"y": "interest (0-100, per keyword)", "rel_week": "weeks relative to Diwali"})
    fig.add_vline(x=0, line_dash="dot")
    fig.write_html(p("output", "aligned_seasons.html"))


# ============================================================ stage: backtest
def wape(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / max(y.sum(), 1e-9))


def _prep(df, categories=None):
    df = df.copy()
    for c in CATEGORICAL:
        cats = categories[c] if categories else sorted(df[c].dropna().unique())
        df[c] = pd.Categorical(df[c], categories=cats)
    return df


def _model():
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31,
                             min_child_samples=20, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, random_state=42, verbose=-1)


def cmd_backtest(args):
    import plotly.express as px

    df = pd.read_parquet(p("data", "features.parquet"))
    cats = {c: sorted(df[c].dropna().unique()) for c in CATEGORICAL}
    df = _prep(df, cats)
    train = df[df["season"] < args.test_season]
    test = df[(df["season"] == args.test_season) & df["rel_week"].between(-12, 4)].copy()
    if train.empty or test.empty:
        sys.exit(f"Not enough data to backtest season {args.test_season}")

    model = _model().fit(train[FEATURES], train["y"])
    test["model"] = model.predict(test[FEATURES]).clip(0, 100)
    test["naive"] = test["last_season"].fillna(test["model"])           # no history -> fall back to model
    test["blend"] = BLEND_W * test["model"] + (1 - BLEND_W) * test["naive"]

    overall = {"LightGBM": wape(test["y"], test["model"]),
               "Naive (last season)": wape(test["y"], test["naive"]),
               f"Blend ({BLEND_W:.0%} model)": wape(test["y"], test["blend"])}
    methods = dict(zip(["lightgbm", "naive", "blend"], overall.values()))
    best = min(methods, key=methods.get)
    p("output", "best_method.json").write_text(json.dumps(
        {"method": best, "test_season": args.test_season, "wape": methods}, indent=2))
    per_kw = (test.groupby("keyword", observed=True)
                  .apply(lambda g: pd.Series({"model_wape": wape(g["y"], g["model"]),
                                              "naive_wape": wape(g["y"], g["naive"])}), include_groups=False)
                  .sort_values("model_wape"))
    imp = (pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
             .rename("importance"))

    per_kw.to_csv(p("output", "backtest_per_keyword.csv"))
    imp.to_csv(p("output", "feature_importance.csv"))
    lines = [f"# Backtest — season {args.test_season} (weeks -12 to +4)", "",
             "| Model | WAPE |", "|---|---|"]
    lines += [f"| {k} | {v:.1%} |" for k, v in overall.items()]
    lines += ["", f"Forecast stage will use: **{best}** (lowest WAPE)."]
    lines += ["", f"Model beats naive on {(per_kw['model_wape'] < per_kw['naive_wape']).sum()}"
                  f"/{len(per_kw)} keywords.", "", "## Feature importance", "", "| Feature | Splits |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in imp.items()]
    p("output", "backtest_summary.md").write_text("\n".join(lines), encoding="utf-8")

    show = per_kw.index[:6]
    long = test[test["keyword"].isin(show)].melt(id_vars=["keyword", "rel_week"],
                                                 value_vars=["y", "model", "naive", "blend"], var_name="series")
    long["series"] = long["series"].replace({"y": "actual"})
    fig = px.line(long, x="rel_week", y="value", color="series", facet_col="keyword", facet_col_wrap=3,
                  title=f"Backtest {args.test_season}: actual vs LightGBM vs naive")
    fig.write_html(p("output", "backtest.html"))
    fig = px.bar(imp.reset_index(), x="importance", y="index", orientation="h", title="Feature importance")
    fig.update_yaxes(autorange="reversed", title=None)
    fig.write_html(p("output", "feature_importance.html"))

    for k, v in overall.items():
        print(f"WAPE {k:<22} {v:.1%}")
    print(f"best method: {best}")
    print(f"-> {p('output', 'backtest_summary.md')}")


# ============================================================ stage: forecast
def cmd_forecast(args):
    df = pd.read_parquet(p("data", "features.parquet"))
    cats = {c: sorted(df[c].dropna().unique()) for c in CATEGORICAL}
    target = args.season
    if target not in DIWALI.year:
        sys.exit(f"Add the Diwali {target} date to DIWALI first.")
    hist = df[df["season"] < target]
    model = _model().fit(_prep(hist, cats)[FEATURES], hist["y"])

    diwali = DIWALI[DIWALI.year == target][0]
    dates = pd.date_range(diwali - pd.Timedelta(weeks=20), diwali + pd.Timedelta(weeks=8), freq="W-SUN")
    keywords = sorted(df["keyword"].unique())
    fut = pd.DataFrame([(d, k) for d in dates for k in keywords], columns=["date", "keyword"])
    fut = add_diwali_features(fut)
    fut = fut[fut["season"] == target]
    fut = add_last_season(fut, hist)
    fut = attach_clusters(fut, load_clusters())
    fut["model"] = model.predict(_prep(fut, cats)[FEATURES]).clip(0, 100)
    fut["naive"] = fut["last_season"].fillna(fut["model"])
    best_file = p("output", "best_method.json")
    method = json.loads(best_file.read_text())["method"] if best_file.exists() else "lightgbm"
    fut["forecast"] = {"lightgbm": fut["model"], "naive": fut["naive"],
                       "blend": BLEND_W * fut["model"] + (1 - BLEND_W) * fut["naive"]}[method]
    print(f"method: {method} (from backtest)")

    missing = fut["last_season"].isna().mean()
    if missing > 0.2:
        print(f"note: {missing:.0%} of rows have no last-season value (season {target - 1} still incomplete). "
              f"Re-run after more weeks of data arrive.")
    fut[["date", "keyword", "theme", "intent", "rel_week", "forecast"]].to_csv(p("output", "forecast.csv"), index=False)
    print(f"Forecast {target}: {len(keywords)} keywords x {len(dates)} weeks -> {p('output', 'forecast.csv')}")


# ============================================================ stage: calendar
def cluster_metrics(fc, hist, clusters):
    rows = []
    for kw, g in fc.sort_values("date").groupby("keyword"):
        peak = g["forecast"].max()
        if peak <= 0:
            continue
        peak_date = g.loc[g["forecast"].idxmax(), "date"]
        ramp = g.loc[g["forecast"] >= 0.2 * peak, "date"].min()
        after = g[g["date"] > peak_date]
        below = after.loc[after["forecast"] < 0.3 * peak, "date"].min()
        decay = int((below - peak_date).days // 7) if pd.notna(below) else None
        h = hist[hist["keyword"] == kw]
        off = h.loc[h["rel_week"].abs() > 12, "y"].mean()
        rows.append({"keyword": kw, "ramp_start": ramp, "peak_date": peak_date, "decay_weeks": decay,
                     "decay_end": below if pd.notna(below) else g["date"].max(),
                     "evergreen_ratio": round(float(off) / 100, 2) if pd.notna(off) else 0.0,
                     "window_mean": g.loc[g["rel_week"].between(-8, 0), "forecast"].mean(),
                     "trends_peak": h["interest"].max()})
    m = pd.DataFrame(rows).merge(clusters, left_on="keyword", right_on="primary_keyword", how="left")
    # Size: Keyword Planner volume if available, else anchor-scaled Trends peak.
    size = m["total_volume"].fillna(0) if m["total_volume"].notna().any() else m["trends_peak"]
    raw = size * m["intent"].map(INTENT_W).fillna(0.5) * m["window_mean"] / 100
    m["priority"] = (raw / raw.max() * 100).round(1) if raw.max() > 0 else 0
    return m.sort_values("priority", ascending=False)


def cmd_calendar(args):
    fc = pd.read_csv(p("output", "forecast.csv"), parse_dates=["date"])
    hist = pd.read_parquet(p("data", "features.parquet"))
    clusters = load_clusters()
    m = cluster_metrics(fc, hist, clusters)
    m["publish_by"] = m["ramp_start"] - pd.Timedelta(weeks=args.lead_weeks)
    m["refresh_by"] = m["ramp_start"] - pd.Timedelta(weeks=args.lead_weeks // 2)
    m["url_strategy"] = np.where(m["evergreen_ratio"] > 0.3, "evergreen page (year-round)",
                                 "seasonal page on a yearless URL")
    cols = ["cluster_name", "primary_keyword", "theme", "intent", "page_type", "priority",
            "publish_by", "refresh_by", "ramp_start", "peak_date", "decay_weeks",
            "decay_end", "evergreen_ratio", "url_strategy", "url_slug"]
    cols = [c for c in cols if c in m]
    cal = m[cols]
    cal.to_csv(p("output", "content_calendar.csv"), index=False, date_format="%Y-%m-%d")

    with pd.option_context("display.width", 140, "display.max_columns", 8):
        print(cal[["primary_keyword", "priority", "publish_by", "peak_date", "url_strategy"]]
              .head(10).to_string(index=False))
    print(f"-> {p('output', 'content_calendar.csv')}")


# ============================================================ stage: report
def cmd_report(args):
    template = Path(__file__).with_name("report_template.html")
    cal = pd.read_csv(p("output", "content_calendar.csv"))
    fc = pd.read_csv(p("output", "forecast.csv"))
    feats = pd.read_parquet(p("data", "features.parquet"))
    best = json.loads(p("output", "best_method.json").read_text())
    imp = pd.read_csv(p("output", "feature_importance.csv"))
    season = int(pd.to_datetime(fc["date"]).dt.year.mode()[0]) if "season" not in fc else int(fc["season"].iloc[0])
    season = args.season if args.season in DIWALI.year else season

    cal["cluster_name"] = cal["cluster_name"].fillna(cal["primary_keyword"])
    for c in ["page_type", "url_slug", "intent", "theme"]:
        if c not in cal:
            cal[c] = ""
    cal = cal.fillna({"page_type": "", "url_slug": "", "intent": "", "theme": "other"})

    curves = []
    last = feats[feats["season"] == season - 1]
    for _, r in cal.sort_values("priority", ascending=False).head(6).iterrows():
        f = fc[fc["keyword"] == r["primary_keyword"]].sort_values("rel_week")
        ly = last[last["keyword"] == r["primary_keyword"]].groupby("rel_week")["y"].mean()
        curves.append({"cluster_name": r["cluster_name"], "theme": r["theme"],
                       "rel_week": f["rel_week"].astype(int).tolist(),
                       "forecast": f["forecast"].round(1).tolist(),
                       "last_year": [None if pd.isna(ly.get(w)) else round(float(ly.get(w)), 1)
                                     for w in f["rel_week"]]})

    labels = {"lightgbm": "LightGBM", "naive": "Same week last year", "blend": "Blend"}
    data = {
        "meta": {"season": season, "diwali": str(DIWALI[DIWALI.year == season][0].date()),
                 "method": best["method"], "method_label": labels.get(best["method"], best["method"]),
                 "wape": best["wape"], "test_season": best["test_season"],
                 "generated": str(pd.Timestamp.today().date()), "n_keywords": int(len(cal))},
        "calendar": json.loads(cal.to_json(orient="records")),
        "curves": curves,
        "importance": [{"feature": f, "value": int(v)} for f, v in zip(imp.iloc[:, 0], imp.iloc[:, 1])],
    }
    html = template.read_text(encoding="utf-8").replace(
        "/*__DATA__*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    out = p("output", "report.html")
    out.write_text(html, encoding="utf-8")
    print(f"Report -> {out}")


def cmd_all(args):
    cmd_features(args)
    cmd_backtest(args)
    cmd_forecast(args)
    cmd_calendar(args)
    cmd_report(args)


# ============================================================ demo data
DEMO = [  # keyword, theme, intent, peak offset (days before Diwali), ramp width (weeks), baseline, volume
    ("diwali gifts", "gifting", "commercial", 7, 4.0, 0.06, 90000),
    ("corporate diwali gifts", "gifting", "commercial", 21, 5.0, 0.04, 40000),
    ("diwali gift hampers", "gifting", "transactional", 10, 3.5, 0.03, 33000),
    ("diwali sale", "sales", "transactional", 14, 3.0, 0.05, 110000),
    ("diwali offers on mobiles", "sales", "transactional", 18, 3.0, 0.04, 27000),
    ("rangoli designs", "decor", "informational", 1, 1.5, 0.12, 300000),
    ("diwali decoration ideas", "decor", "informational", 4, 2.0, 0.05, 74000),
    ("diwali sweets recipes", "recipes", "informational", 2, 1.5, 0.04, 22000),
    ("lakshmi puja vidhi", "rituals", "informational", 0, 1.0, 0.02, 60000),
    ("happy diwali wishes", "greetings", "informational", 0, 0.8, 0.01, 450000),
    ("diwali outfits for women", "fashion", "commercial", 9, 2.5, 0.05, 18000),
    ("dhanteras gold offers", "sales", "transactional", 3, 1.2, 0.03, 15000),
]


def cmd_demo(args):
    rng = np.random.default_rng(7)
    root = Path("demo")
    dates = pd.date_range("2021-11-14", "2026-11-08", freq="W-SUN")
    wide = pd.DataFrame(index=dates)
    for kw, _, _, offset, width, base, vol in DEMO:
        y = np.full(len(dates), base)
        for dw in DIWALI:
            peak = dw - pd.Timedelta(days=offset)
            t = (dates - peak).days.to_numpy() / 7.0
            w = np.where(t < 0, width, width * 0.45)          # slow ramp, fast decay
            growth = 1 + 0.08 * (dw.year - 2021)
            y = y + growth * np.exp(-(t ** 2) / (2 * w ** 2))
        y = y * (vol / 100000) * rng.normal(1, 0.08, len(dates))
        wide[kw] = np.clip(y, 0, None)

    anchor = "diwali gifts"
    others = [k for k in wide.columns if k != anchor]
    out_dir = root / "data" / "trends_csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*.csv"):
        f.unlink()
    for i in range(0, len(others), 4):  # mimic Trends: each export rescaled to its own 0-100
        terms = [anchor] + others[i:i + 4]
        b = wide[terms]
        b = (b / b.to_numpy().max() * 100).round()
        b = b.astype(int).astype(str).replace("0", "<1")
        b.columns = [f"{c}: (India)" for c in b.columns]
        b.index.name = "Week"
        csv = "Category: All categories\n\n" + b.to_csv()
        (out_dir / f"multiTimeline_{i // 4 + 1}.csv").write_text(csv, encoding="utf-8")

    clusters = pd.DataFrame([{
        "cluster_id": i, "cluster_name": kw.title(), "theme": th, "intent": it,
        "page_type": "listicle" if it != "transactional" else "category page",
        "primary_keyword": kw, "url_slug": re.sub(r"[^a-z0-9]+", "-", kw).strip("-"),
        "n_keywords": int(rng.integers(8, 60)), "total_volume": vol,
    } for i, (kw, th, it, _, _, _, vol) in enumerate(DEMO)])
    (root / "output").mkdir(parents=True, exist_ok=True)
    clusters.to_csv(root / "output" / "clusters.csv", index=False)
    print(f"Demo inputs written to {root}/ ({len(DEMO)} keywords, {len(list(out_dir.glob('*.csv')))} Trends exports).")
    print("Next:\n  python forecaster.py --root demo import-csv --dir demo/data/trends_csv\n"
          "  python forecaster.py --root demo all")


# ============================================================ CLI
def main():
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="Project folder holding data/ and output/ (default: .)")
    ap.add_argument("--anchor", default="diwali gifts", help="Term included in every Trends batch")
    ap.add_argument("--test-season", type=int, default=2025)
    ap.add_argument("--season", type=int, default=2027, help="Season to forecast")
    ap.add_argument("--lead-weeks", type=int, default=4, help="Weeks a new page needs before ramp start")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("trends", help="Pull Google Trends with pytrends")
    t.add_argument("--top", type=int, default=30)
    t.add_argument("--timeframe", default="today 5-y")
    t.add_argument("--geo", default="IN")
    t.set_defaults(func=cmd_trends)

    i = sub.add_parser("import-csv", help="Import manual multiTimeline.csv exports")
    i.add_argument("--dir", default="data/trends_csv")
    i.set_defaults(func=cmd_import_csv)

    for name, fn in [("features", cmd_features), ("backtest", cmd_backtest), ("forecast", cmd_forecast),
                     ("calendar", cmd_calendar), ("report", cmd_report), ("all", cmd_all), ("demo", cmd_demo)]:
        sub.add_parser(name).set_defaults(func=fn)

    args = ap.parse_args()
    ROOT = Path(args.root)
    args.func(args)


if __name__ == "__main__":
    main()
