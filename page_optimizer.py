#!/usr/bin/env python3
"""
Project 5 - Diwali sale page optimizer.

Audit a sale page with a 100-point rubric, have an LLM rewrite meta/H1/intro + FAQs,
generate JSON-LD, and write a before/after HTML report.

  # single page, full optimization
  python page_optimizer.py --url https://example.in/diwali-sale --keyword "diwali sale" --brand "Example"

  # competitor comparison, audit only (no API cost)
  python page_optimizer.py --urls competitors.txt --keyword "diwali sale" --no-llm

  # offline / JS-heavy page saved from the browser (Ctrl+S)
  python page_optimizer.py --file saved.html --url https://example.in/diwali-sale --keyword "diwali sale"
"""
import argparse
import copy
import csv
import html as htmllib
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

UA = "Mozilla/5.0 (compatible; DiwaliSEOAudit/1.0)"
RELEVANT_SCHEMA = {"Product", "Offer", "AggregateOffer", "ItemList", "FAQPage", "SaleEvent",
                   "CollectionPage", "BreadcrumbList"}


# ---------------------------------------------------------------- step 1: fetch
def allowed_by_robots(url):
    from urllib.robotparser import RobotFileParser
    p = urlparse(url)
    rp = RobotFileParser(f"{p.scheme}://{p.netloc}/robots.txt")
    try:
        rp.read()
    except Exception:
        return True
    return rp.can_fetch(UA, url)


def fetch(url, render=False):
    if not allowed_by_robots(url):
        raise PermissionError(f"robots.txt disallows {url}")
    if render:  # for JS-rendered pages: pip install playwright && playwright install chromium
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(user_agent=UA)
            page.goto(url, wait_until="networkidle", timeout=45000)
            content = page.content()
            browser.close()
            return content
    import requests
    r = requests.get(url, headers={"User-Agent": UA, "Accept-Language": "en-IN,en;q=0.9"}, timeout=20)
    r.raise_for_status()
    return r.text


# ---------------------------------------------------------------- step 2: extract
def _schema_types(node, out):
    if isinstance(node, dict):
        t = node.get("@type")
        if isinstance(t, str):
            out.add(t)
        elif isinstance(t, list):
            out.update(x for x in t if isinstance(x, str))
        for v in node.values():
            _schema_types(v, out)
    elif isinstance(node, list):
        for v in node:
            _schema_types(v, out)


def extract(html, url=""):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "lxml")

    schema = set()
    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            _schema_types(json.loads(tag.string or tag.get_text() or ""), schema)
        except (json.JSONDecodeError, TypeError):
            continue

    def meta(key, attr="name"):
        t = soup.find("meta", attrs={attr: key})
        return (t.get("content") or "").strip() if t else ""

    canonical = soup.find("link", attrs={"rel": "canonical"})
    host = urlparse(url).netloc
    links = [a.get("href", "") for a in soup.find_all("a", href=True)]
    internal = [h for h in links if h.startswith("/") or (host and host in h)]
    images = soup.find_all("img")
    headings_q = [h.get_text(" ", strip=True) for h in soup.find_all(["h2", "h3", "h4", "summary", "dt"])]

    for t in soup(["script", "style", "noscript", "template", "svg", "iframe"]):
        t.decompose()
    main = soup.find("main")
    if main is None:
        for t in soup(["header", "nav", "footer"]):
            t.decompose()
        main = soup.body or soup
    paras = [p.get_text(" ", strip=True) for p in main.find_all("p")]
    text = main.get_text(" ", strip=True)

    return {
        "url": url,
        "title": soup.title.get_text(strip=True) if soup.title else "",
        "meta_description": meta("description"),
        "robots": meta("robots"),
        "og_title": meta("og:title", "property"),
        "canonical": canonical.get("href", "") if canonical else "",
        "lang": (soup.html.get("lang", "") if soup.html else ""),
        "h1": [h.get_text(" ", strip=True) for h in soup.find_all("h1")],
        "h2": [h.get_text(" ", strip=True) for h in soup.find_all("h2")][:30],
        "first_para": next((p for p in paras if len(p.split()) >= 15), ""),
        "word_count": len(text.split()),
        "images": len(images),
        "images_missing_alt": sum(1 for i in images if not (i.get("alt") or "").strip()),
        "internal_links": len(internal),
        "external_links": len(links) - len(internal),
        "schema_types": sorted(schema),
        "has_faq": any(re.search(r"\bfaq|frequently asked", h, re.I) for h in headings_q)
                   or sum(h.endswith("?") for h in headings_q) >= 2 or "FAQPage" in schema,
        "prices_found": sorted(set(re.findall(r"(?:\u20b9|Rs\.?)\s?[\d,]+(?:\.\d+)?", text)))[:15],
        "discounts_found": sorted(set(m.lower() for m in re.findall(r"\b(?:up to\s)?\d{1,2}\s?%\s?off\b", text, re.I)))[:10],
        "text_excerpt": text[:4000],
    }


# ---------------------------------------------------------------- step 3: score
def _has_kw(s, kw):
    s = (s or "").lower()
    return all(tok in s for tok in kw.lower().split())


def score(d, kw):
    alt_ok = d["images"] == 0 or (d["images"] - d["images_missing_alt"]) / d["images"] >= 0.9
    fp_words = len(d["first_para"].split())
    checks = [
        ("title_length", "Title 30-60 chars", 10, 30 <= len(d["title"]) <= 60, f"{len(d['title'])} chars"),
        ("title_kw", "Keyword in title", 10, _has_kw(d["title"], kw), d["title"][:70]),
        ("meta_length", "Meta description 70-160 chars", 10, 70 <= len(d["meta_description"]) <= 160,
         f"{len(d['meta_description'])} chars"),
        ("meta_kw", "Keyword in meta description", 5, _has_kw(d["meta_description"], kw), ""),
        ("single_h1", "Exactly one H1", 10, len(d["h1"]) == 1, f"{len(d['h1'])} H1(s)"),
        ("h1_kw", "Keyword in H1", 5, any(_has_kw(h, kw) for h in d["h1"]), "; ".join(d["h1"])[:70]),
        ("word_count", "300+ words of content", 10, d["word_count"] >= 300, f"{d['word_count']} words"),
        ("answer_block", "Direct-answer intro (40-90 words, has keyword)", 10,
         40 <= fp_words <= 90 and _has_kw(d["first_para"], kw), f"{fp_words} words"),
        ("faq", "FAQ section present", 10, d["has_faq"], ""),
        ("schema_any", "Any JSON-LD present", 5, bool(d["schema_types"]), ", ".join(d["schema_types"]) or "none"),
        ("schema_relevant", "Sale-relevant schema (Product/Offer/ItemList/FAQ...)", 5,
         bool(RELEVANT_SCHEMA & set(d["schema_types"])), ""),
        ("img_alt", "90%+ images have alt text", 5, alt_ok, f"{d['images_missing_alt']}/{d['images']} missing"),
        ("canonical", "Canonical tag set", 5, bool(d["canonical"]), d["canonical"][:70]),
    ]
    rows = [{"id": i, "check": lbl, "points": pts if ok else 0, "max": pts, "passed": ok, "detail": det}
            for i, lbl, pts, ok, det in checks]
    return sum(r["points"] for r in rows), rows


# ---------------------------------------------------------------- step 4: LLM optimize
OPT_SYSTEM = ("You are a senior technical SEO for Indian e-commerce, optimizing Diwali sale pages "
              "for Google and AI answer engines. Never invent prices, discounts, dates or product "
              "claims that are not in the page data; use placeholders like [X% off] instead. Reply with JSON only.")


def optimize(d, kw, brand, model=None):
    from llm import llm_json

    page = {k: d[k] for k in ("url", "title", "meta_description", "h1", "h2", "first_para",
                              "prices_found", "discounts_found", "schema_types")}
    prompt = f"""Target keyword: "{kw}"
Brand: {brand}

Current page data:
{json.dumps(page, ensure_ascii=False, indent=2)}

Visible page text (truncated):
{d['text_excerpt']}

Return JSON:
{{
  "title": "30-60 chars, keyword near the start, brand at end",
  "meta_description": "120-155 chars, keyword + a concrete benefit from the page + CTA",
  "h1": "one H1 containing the keyword",
  "intro_answer": "50-70 word paragraph that directly answers what the sale is, what's discounted and until when (placeholders if unknown) - written to be quotable by AI Overviews",
  "faqs": [{{"q": "real question shoppers search", "a": "40-60 word answer based only on page facts or placeholders"}}],
  "suggested_h2s": ["5-8 H2s covering categories, offers, delivery timelines, gifting"],
  "internal_link_ideas": ["anchor text -> target page type"],
  "issues": ["most important problems you see, highest impact first"]
}}
Give exactly 5 FAQs."""
    return llm_json(prompt, system=OPT_SYSTEM, model=model, max_tokens=2500)


def build_jsonld(opt, url, brand, sale_start=None, sale_end=None):
    graph = [{"@type": "WebPage", "@id": f"{url}#webpage", "url": url, "name": opt["title"],
              "description": opt["meta_description"], "inLanguage": "en-IN"}]
    if opt.get("faqs"):
        graph.append({"@type": "FAQPage", "@id": f"{url}#faq", "mainEntity": [
            {"@type": "Question", "name": f["q"], "acceptedAnswer": {"@type": "Answer", "text": f["a"]}}
            for f in opt["faqs"]]})
    if sale_start and sale_end:  # only with real dates - never guessed
        graph.append({"@type": "SaleEvent", "name": opt["h1"], "startDate": sale_start, "endDate": sale_end,
                      "eventAttendanceMode": "https://schema.org/OnlineEventAttendanceMode",
                      "location": {"@type": "VirtualLocation", "url": url},
                      "organizer": {"@type": "Organization", "name": brand}})
    return {"@context": "https://schema.org", "@graph": graph}


def projected(d, opt, has_jsonld):
    p = copy.deepcopy(d)
    p.update(title=opt["title"], meta_description=opt["meta_description"], h1=[opt["h1"]],
             first_para=opt["intro_answer"], has_faq=bool(opt.get("faqs")))
    if has_jsonld:
        p["schema_types"] = sorted(set(p["schema_types"]) | {"WebPage", "FAQPage"})
    p["word_count"] += len(opt["intro_answer"].split()) + sum(len(f["a"].split()) + len(f["q"].split())
                                                              for f in opt.get("faqs", []))
    return p


# ---------------------------------------------------------------- step 5: report
def esc(s):
    return htmllib.escape(str(s))


def write_report(path, d, kw, before, opt=None, after=None, jsonld=None):
    b_score, b_rows = before
    rows = ""
    a_map = {r["id"]: r for r in after[1]} if after else {}
    for r in b_rows:
        a = a_map.get(r["id"])
        rows += (f"<tr><td>{esc(r['check'])}</td><td class='{'ok' if r['passed'] else 'bad'}'>"
                 f"{r['points']}/{r['max']}</td>"
                 + (f"<td class='{'ok' if a['passed'] else 'bad'}'>{a['points']}/{a['max']}</td>" if a else "")
                 + f"<td>{esc(r['detail'])}</td></tr>")
    head_after = "<th>After</th>" if after else ""
    score_line = f"<b>{b_score}</b>/100" + (f" &rarr; <b>{after[0]}</b>/100 (projected)" if after else "")

    opt_html = ""
    if opt:
        tags = (f'<title>{opt["title"]}</title>\n<meta name="description" content="{opt["meta_description"]}">\n'
                f'<h1>{opt["h1"]}</h1>\n<p>{opt["intro_answer"]}</p>')
        faqs = "".join(f"<details><summary>{esc(f['q'])}</summary><p>{esc(f['a'])}</p></details>"
                       for f in opt.get("faqs", []))
        lis = lambda xs: "".join(f"<li>{esc(x)}</li>" for x in xs)
        opt_html = f"""
<h2>Priority issues</h2><ol>{lis(opt.get('issues', []))}</ol>
<h2>Rewritten head &amp; intro</h2><pre>{esc(tags)}</pre>
<h2>FAQ block</h2>{faqs}
<h2>Suggested H2 outline</h2><ul>{lis(opt.get('suggested_h2s', []))}</ul>
<h2>Internal link ideas</h2><ul>{lis(opt.get('internal_link_ideas', []))}</ul>
<h2>JSON-LD (paste in &lt;head&gt;)</h2><pre>{esc('<script type="application/ld+json">' + chr(10) + json.dumps(jsonld, ensure_ascii=False, indent=2) + chr(10) + '</script>')}</pre>"""

    path.write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>SEO Audit</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#222}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ddd;padding:6px 8px;text-align:left;vertical-align:top}}
.ok{{background:#e7f6ec}}.bad{{background:#fdecea}}pre{{background:#f5f5f5;padding:12px;overflow-x:auto;white-space:pre-wrap}}
details{{border:1px solid #ddd;border-radius:6px;padding:8px;margin:6px 0}}summary{{font-weight:600;cursor:pointer}}</style></head><body>
<h1>Diwali Sale Page Audit</h1>
<p><b>URL:</b> {esc(d['url'])}<br><b>Keyword:</b> {esc(kw)}<br><b>Score:</b> {score_line}</p>
<p><b>Prices on page:</b> {esc(', '.join(d['prices_found']) or 'none detected')} &nbsp; <b>Discounts:</b> {esc(', '.join(d['discounts_found']) or 'none detected')}</p>
<table><tr><th>Check</th><th>Before</th>{head_after}<th>Detail</th></tr>{rows}</table>
{opt_html}
<p style="color:#777;font-size:13px">"After" scores are projected from the generated changes. Validate JSON-LD at validator.schema.org and search.google.com/test/rich-results before deploying.</p>
</body></html>""", encoding="utf-8")


def slugify(url):
    p = urlparse(url)
    return re.sub(r"[^a-z0-9]+", "-", (p.netloc + p.path).lower()).strip("-")[:80] or "page"


def run_one(url, args, html=None):
    html = html or fetch(url, args.render)
    d = extract(html, url)
    before = score(d, args.keyword)
    out = Path(args.out_dir) / slugify(url)
    out.mkdir(parents=True, exist_ok=True)
    result = {"page": {k: v for k, v in d.items() if k != "text_excerpt"},
              "before": {"score": before[0], "checks": before[1]}}

    brand = args.brand or urlparse(url).netloc or "the brand"
    opt = after = jsonld = None
    if not args.no_llm:
        opt = optimize(d, args.keyword, brand, args.llm_model)
        jsonld = build_jsonld(opt, url, brand, args.sale_start, args.sale_end)
        after = score(projected(d, opt, True), args.keyword)
        result.update(optimized=opt, jsonld=jsonld, after={"score": after[0], "checks": after[1]})

    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(out / "report.html", d, args.keyword, before, opt, after, jsonld)
    print(f"{url}: {before[0]}/100" + (f" -> {after[0]}/100" if after else "") + f"  [{out}/report.html]")
    return d, before, after


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url")
    p.add_argument("--urls", help="Text file with one URL per line (comparison mode)")
    p.add_argument("--file", help="Local saved HTML file (add --url for link/canonical context)")
    p.add_argument("--keyword", required=True)
    p.add_argument("--brand", default="")
    p.add_argument("--out-dir", default="audit_output")
    p.add_argument("--no-llm", action="store_true", help="Audit + score only")
    p.add_argument("--render", action="store_true", help="Render JS with Playwright")
    p.add_argument("--llm-model", default=None)
    p.add_argument("--sale-start", help="ISO date, e.g. 2026-10-25 (adds SaleEvent schema)")
    p.add_argument("--sale-end", help="ISO date, e.g. 2026-11-10")
    args = p.parse_args()
    if not (args.url or args.urls or args.file) or (args.urls and (args.url or args.file)):
        p.error("use --url, --file [--url], or --urls")

    if args.file:
        html = Path(args.file).read_text(encoding="utf-8", errors="replace")
        run_one(args.url or f"file://{Path(args.file).name}", args, html)
        return
    if args.url:
        run_one(args.url, args)
        return

    urls = [u.strip() for u in Path(args.urls).read_text().splitlines() if u.strip() and not u.startswith("#")]
    rows = []
    for u in urls:
        try:
            d, before, after = run_one(u, args)
            row = {"url": u, "score": before[0], **({"projected": after[0]} if after else {})}
            row.update({r["id"]: "Y" if r["passed"] else "N" for r in before[1]})
            row.update(words=d["word_count"], schema="|".join(d["schema_types"]))
            rows.append(row)
        except Exception as e:
            print(f"{u}: FAILED - {e}", file=sys.stderr)
    if rows:
        rows.sort(key=lambda r: r["score"], reverse=True)
        cols = list(dict.fromkeys(k for r in rows for k in r))
        path = Path(args.out_dir) / "comparison.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"Comparison -> {path}")


if __name__ == "__main__":
    main()
