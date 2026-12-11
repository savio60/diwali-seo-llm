#!/usr/bin/env python3
"""
Project 3 - Diwali festive keyword intent map.

Step 1  collect : expand seed keywords via Google Autocomplete (seed + a-z + modifiers)
Step 2  map     : embed -> cluster -> LLM-label each cluster -> topical map

  python keyword_map.py collect --seeds seeds.txt --out data/keywords.csv
  python keyword_map.py map --in data/keywords.csv --volumes data/volumes.csv --out-dir output --viz
"""
import argparse
import csv
import json
import re
import string
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

AUTOCOMPLETE_URL = "https://suggestqueries.google.com/complete/search"
MODIFIERS = ["best", "how to", "ideas", "for", "near me", "online", "under", "2026",
             "images", "wishes", "what", "why", "when", "list"]
THEMES = ["gifting", "decor", "recipes", "rituals", "sales", "greetings", "fashion", "travel", "other"]
INTENTS = ["informational", "commercial", "transactional", "navigational"]
PAGE_TYPES = ["listicle", "category page", "product page", "how-to guide", "explainer",
              "faq page", "tool/calculator", "image gallery"]


def normalize(kw):
    kw = kw.lower().strip()
    kw = re.sub(r"[^\w\s\u0900-\u0DFF\u20b9-]", " ", kw)  # keep Indic scripts and the rupee sign
    return re.sub(r"\s+", " ", kw).strip()


# ---------------------------------------------------------------- step 1: collect
def autocomplete(session, query, hl, gl):
    r = session.get(AUTOCOMPLETE_URL, timeout=10, params={
        "client": "firefox", "q": query, "hl": hl, "gl": gl, "ie": "utf-8", "oe": "utf-8"})
    r.raise_for_status()
    data = r.json()
    return data[1] if len(data) > 1 else []


def cmd_collect(args):
    import requests

    seeds = [normalize(l) for l in Path(args.seeds).read_text(encoding="utf-8").splitlines() if l.strip()]
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (keyword-research script)"
    found = {s: s for s in seeds}

    for seed in seeds:
        queries = ([seed] + [f"{seed} {c}" for c in string.ascii_lowercase]
                   + [f"{m} {seed}" for m in MODIFIERS] + [f"{seed} {m}" for m in MODIFIERS])
        for q in queries:
            try:
                for sug in autocomplete(session, q, args.hl, args.gl):
                    kw = normalize(sug)
                    if kw and kw not in found:
                        found[kw] = seed
            except Exception as e:
                print(f"  ! {q!r}: {e}", file=sys.stderr)
            time.sleep(args.delay)
        print(f"[{seed}] running total: {len(found)} keywords")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["keyword", "seed"])
        for kw, seed in sorted(found.items()):
            w.writerow([kw, seed])
    print(f"Saved {len(found)} keywords -> {out}")


# ---------------------------------------------------------------- step 2: map
def parse_volume(v):
    """Handles '1,300', '1K - 10K' (takes lower bound), '2.5K', blanks."""
    if v is None:
        return 0
    m = re.search(r"([\d.,]+)\s*([KkMm]?)", str(v))
    if not m:
        return 0
    num = float(m.group(1).replace(",", ""))
    mult = {"k": 1_000, "m": 1_000_000}.get(m.group(2).lower(), 1)
    return int(num * mult)


def load_keywords(path, volumes_path=None):
    with open(path, encoding="utf-8") as f:
        kws = list(dict.fromkeys(normalize(r["keyword"]) for r in csv.DictReader(f) if r.get("keyword")))
    kws = [k for k in kws if k]
    volumes = {}
    if volumes_path:
        with open(volumes_path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                volumes[normalize(r["keyword"])] = parse_volume(r.get("volume"))
    return kws, volumes


def embed(keywords, model_name):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    return model.encode(keywords, batch_size=64, normalize_embeddings=True, show_progress_bar=True)


def cluster(emb, threshold, min_size, attach_sim=0.5):
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering

    labels = AgglomerativeClustering(n_clusters=None, distance_threshold=threshold,
                                     metric="cosine", linkage="average").fit_predict(emb)
    sizes = Counter(labels)
    big = [c for c, n in sizes.items() if n >= min_size]
    out = labels.copy()
    if big:
        cents = []
        for c in big:
            v = emb[labels == c].mean(axis=0)
            cents.append(v / np.linalg.norm(v))
        C = np.stack(cents)
        for i, lab in enumerate(labels):
            if sizes[lab] < min_size:  # attach tiny clusters to the nearest big one, else mark unclustered
                sims = C @ emb[i]
                j = int(sims.argmax())
                out[i] = big[j] if sims[j] >= attach_sim else -1
    # renumber 0..n by size, keep -1
    order = [c for c, _ in Counter(l for l in out if l != -1).most_common()]
    remap = {c: i for i, c in enumerate(order)}
    remap[-1] = -1
    return [remap[l] for l in out]


LABEL_SYSTEM = ("You are a senior SEO strategist for the Indian market building a Diwali content "
                "strategy. You label keyword clusters precisely. Reply with JSON only.")


def label_cluster(keywords, brand, model):
    from llm import llm_json

    sample = "\n".join(f"- {k}" for k in keywords[:40])
    prompt = f"""Brand/site context: {brand}

Keyword cluster ({len(keywords)} keywords; highest-volume first):
{sample}

Return a JSON object:
{{
  "cluster_name": "2-5 word descriptive name",
  "theme": "one of {THEMES}",
  "intent": "dominant search intent, one of {INTENTS}",
  "page_type": "best page format to rank, one of {PAGE_TYPES}",
  "primary_keyword": "single best target keyword, copied exactly from the list",
  "suggested_title": "SEO title, max 60 characters",
  "url_slug": "kebab-case slug without year so it can be reused every Diwali",
  "content_angle": "one sentence: what the page must cover to satisfy this intent",
  "evergreen": true or false (true if the same URL can be refreshed every year)
}}"""
    data = llm_json(prompt, system=LABEL_SYSTEM, model=model, max_tokens=600)
    data["theme"] = data.get("theme") if data.get("theme") in THEMES else "other"
    data["intent"] = data.get("intent") if data.get("intent") in INTENTS else "informational"
    data["page_type"] = data.get("page_type") if data.get("page_type") in PAGE_TYPES else "explainer"
    return data


def write_viz(emb, keywords, labels, names, path):
    import plotly.express as px
    from sklearn.manifold import TSNE

    perplexity = max(5, min(30, len(keywords) // 4))
    xy = TSNE(n_components=2, metric="cosine", init="random", perplexity=perplexity,
              random_state=42).fit_transform(emb)
    fig = px.scatter(x=xy[:, 0], y=xy[:, 1], color=[names.get(l, "Unclustered") for l in labels],
                     hover_name=keywords, title="Diwali keyword clusters", height=750)
    fig.update_layout(legend_title_text="Cluster", xaxis_visible=False, yaxis_visible=False)
    fig.write_html(path)


def cmd_map(args):
    keywords, volumes = load_keywords(args.input, args.volumes)
    if len(keywords) < 5:
        sys.exit("Need at least 5 keywords.")
    print(f"Loaded {len(keywords)} keywords ({len(volumes)} with volume)")

    emb = embed(keywords, args.embed_model)
    labels = cluster(emb, args.threshold, args.min_size)

    members = defaultdict(list)
    for kw, lab in zip(keywords, labels):
        members[lab].append(kw)

    clusters = []
    for cid, kws in sorted(members.items()):
        kws.sort(key=lambda k: volumes.get(k, 0), reverse=True)
        total_vol = sum(volumes.get(k, 0) for k in kws)
        if cid == -1:
            info = {"cluster_name": "Unclustered", "theme": "other", "intent": "", "page_type": "",
                    "primary_keyword": "", "suggested_title": "", "url_slug": "",
                    "content_angle": "Review manually", "evergreen": False}
        else:
            print(f"Labelling cluster {cid} ({len(kws)} kws)...")
            info = label_cluster(kws, args.brand, args.llm_model)
        clusters.append({"cluster_id": cid, "n_keywords": len(kws), "total_volume": total_vol,
                         "keywords": kws, **info})

    # priority = volume if we have it, else keyword count
    clusters.sort(key=lambda c: (c["cluster_id"] != -1, c["total_volume"] or c["n_keywords"]), reverse=True)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    by_id = {c["cluster_id"]: c for c in clusters}

    with (out / "keywords_labeled.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["keyword", "volume", "cluster_id", "cluster_name", "theme", "intent", "page_type"])
        for kw, lab in zip(keywords, labels):
            c = by_id[lab]
            w.writerow([kw, volumes.get(kw, ""), lab, c["cluster_name"], c["theme"], c["intent"], c["page_type"]])

    cols = ["cluster_id", "cluster_name", "theme", "intent", "page_type", "primary_keyword",
            "suggested_title", "url_slug", "n_keywords", "total_volume", "evergreen", "content_angle"]
    with (out / "clusters.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols + ["sample_keywords"])
        for c in clusters:
            w.writerow([c[k] for k in cols] + ["; ".join(c["keywords"][:8])])

    # topical map: theme pillar -> cluster pages
    pillars = defaultdict(list)
    for c in clusters:
        if c["cluster_id"] != -1:
            pillars[c["theme"]].append(c)
    topical = {theme: {"pillar_page": f"/diwali/{theme}/",
                       "total_volume": sum(c["total_volume"] for c in cs),
                       "cluster_pages": [{k: c[k] for k in cols} for c in cs]}
               for theme, cs in pillars.items()}
    (out / "topical_map.json").write_text(json.dumps(topical, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"# Diwali Topical Map - {args.brand}", ""]
    for theme, p in sorted(topical.items(), key=lambda kv: kv[1]["total_volume"], reverse=True):
        lines += [f"## Pillar: Diwali {theme.title()}  (`{p['pillar_page']}`)", ""]
        lines += ["| Page | Intent | Format | Target keyword | Slug | Kws | Volume |",
                  "|---|---|---|---|---|---|---|"]
        for c in p["cluster_pages"]:
            lines.append(f"| {c['suggested_title']} | {c['intent']} | {c['page_type']} | "
                         f"{c['primary_keyword']} | /diwali/{theme}/{c['url_slug']}/ | "
                         f"{c['n_keywords']} | {c['total_volume'] or '-'} |")
        lines.append("")
    (out / "topical_map.md").write_text("\n".join(lines), encoding="utf-8")

    if args.viz:
        names = {c["cluster_id"]: c["cluster_name"] for c in clusters}
        write_viz(emb, keywords, labels, names, out / "clusters_viz.html")

    print(f"Done: {len(clusters)} clusters -> {out}/")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="Expand seeds via Google Autocomplete")
    c.add_argument("--seeds", required=True, help="Text file, one seed keyword per line")
    c.add_argument("--out", default="data/keywords.csv")
    c.add_argument("--hl", default="en", help="Language: en, hi, mr, ta, gu ...")
    c.add_argument("--gl", default="in")
    c.add_argument("--delay", type=float, default=0.4, help="Seconds between requests")
    c.set_defaults(func=cmd_collect)

    m = sub.add_parser("map", help="Cluster + label + build topical map")
    m.add_argument("--in", dest="input", required=True)
    m.add_argument("--volumes", help="CSV with columns keyword,volume (e.g. Keyword Planner export)")
    m.add_argument("--out-dir", default="output")
    m.add_argument("--brand", default="An Indian online gifting & sweets store")
    m.add_argument("--embed-model", default="paraphrase-multilingual-MiniLM-L12-v2")
    m.add_argument("--llm-model", default=None)
    m.add_argument("--threshold", type=float, default=0.35, help="Cosine distance cut; lower = tighter clusters")
    m.add_argument("--min-size", type=int, default=4)
    m.add_argument("--viz", action="store_true", help="Write interactive t-SNE cluster plot")
    m.set_defaults(func=cmd_map)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
