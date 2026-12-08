#!/usr/bin/env python3
"""Scholarly head tags for the blog post on the personal site.

Builds two things for the post page, from the blog's seo/page.json and the date in
social/homepage_post.md:

  - Google Scholar (Highwire Press) tags: citation_title, one citation_author per author
    (name only, no affiliation), citation_publication_date (YYYY/MM/DD), citation_pdf_url
    when a report PDF sits in the same folder as the page, and one
    citation_technical_report_institution per affiliation;
  - a ScholarlyArticle JSON-LD block with author affiliations and sameAs profile links.

publish.py (site step) puts the result into a per-page head include of the site. The theme's
own seo.html already writes the title, description, canonical link and the basic Open Graph
tags, so site_head() drops those from seo/out/head.html before adding the tags built here,
and the ScholarlyArticle block replaces head.html's BlogPosting block (one article entity
per page).

Profile links whose value still holds PLACEHOLDER are left out of the output and listed as
to-do items. Fill PROFILES before launch.

    python release/site_meta.py --blog-dir <blog folder>                 # print the tags
    python release/site_meta.py --blog-dir <blog folder> --pdf-name moe-routing-predictability.pdf
    python release/site_meta.py --blog-dir <blog folder> --out head-meta.html
"""
import argparse
import html
import json
import os
import re
import sys
from pathlib import Path

SITE_URL = "https://daizedong.github.io"
CODE_REPO_URL = "https://github.com/DaizeDong/moe-routing-predictability"
HF_MODEL_URL = "https://huggingface.co/DaizeDong/moe-routing-predictors"
HF_DATASET_URL = "https://huggingface.co/datasets/DaizeDong/moe-routing-predictor-prompts"

# Public profile links per author, used as schema.org sameAs. Values containing
# PLACEHOLDER are skipped until they are filled in.
PROFILES = {
    "Daize Dong": [
        "https://daizedong.github.io/",
        "https://orcid.org/PLACEHOLDER-DAIZE-DONG",
        "https://scholar.google.com/citations?user=WESZ8YkAAAAJ",
        "https://github.com/DaizeDong",
        "https://huggingface.co/DaizeDong",
        "https://x.com/DaizeDongCS",
    ],
    "Shwai He": [
        "https://orcid.org/PLACEHOLDER-SHWAI-HE",
    ],
    "Huanwei Di": [
        "https://orcid.org/PLACEHOLDER-HUANWEI-DI",
    ],
    "Ximeng Sun": [
        "https://orcid.org/PLACEHOLDER-XIMENG-SUN",
    ],
    "Jiang Liu": [
        "https://orcid.org/PLACEHOLDER-JIANG-LIU",
    ],
    "Ang Li": [
        "https://orcid.org/PLACEHOLDER-ANG-LI",
    ],
    "Hongyi Wang": [
        "https://orcid.org/PLACEHOLDER-HONGYI-WANG",
    ],
}

# Tags in seo/out/head.html that the site theme (_includes/seo.html) already writes.
THEME_TAGS = re.compile(
    r'^\s*(<title>|<link rel="canonical"|<meta name="description"|'
    r'<meta property="(og:locale|og:site_name|og:title|og:type|og:description|og:url|'
    r'article:published_time)")')
OG_IMAGE = re.compile(r'^\s*<meta property="og:image"')
JSONLD_BLOCK = re.compile(r'<script type="application/ld\+json">.*?</script>\s*', re.S)

ABOUT = ["Mixture of experts", "Expert routing", "Large language model inference"]


def read_page(blog_dir):
    path = Path(blog_dir) / "seo" / "page.json"
    if not path.exists():
        raise SystemExit(f"missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def post_date(blog_dir):
    """The date: field of social/homepage_post.md as YYYY-MM-DD, or None."""
    path = Path(blog_dir) / "social" / "homepage_post.md"
    if not path.exists():
        return None
    m = re.search(r"(?m)^date:\s*['\"]?(\d{4}-\d{2}-\d{2})", path.read_text(encoding="utf-8"))
    return m.group(1) if m else None


def keywords(blog_dir):
    meta = Path(blog_dir) / "seo" / "out" / "meta.json"
    if meta.exists():
        try:
            return json.loads(meta.read_text(encoding="utf-8")).get("keywords") or []
        except json.JSONDecodeError:
            pass
    return []


def affiliations(page):
    seen = []
    for a in page["authors"]:
        for org in a.get("affiliation") or []:
            if org not in seen:
                seen.append(org)
    return seen


def same_as(name):
    return [u for u in PROFILES.get(name, []) if "PLACEHOLDER" not in u]


def todo(page):
    return [f"{a['name']}: {u}" for a in page["authors"]
            for u in PROFILES.get(a["name"], []) if "PLACEHOLDER" in u]


def scholar_tags(page, date, pdf_url):
    e = lambda s: html.escape(s, quote=True)
    rows = [f'<meta name="citation_title" content="{e(page["title"])}">']
    rows += [f'<meta name="citation_author" content="{e(a["name"])}">' for a in page["authors"]]
    rows.append(f'<meta name="citation_publication_date" content="{date.replace("-", "/")}">')
    rows.append(f'<meta name="citation_abstract_html_url" content="{e(page["url"])}">')
    if pdf_url:
        rows.append(f'<meta name="citation_pdf_url" content="{e(pdf_url)}">')
    rows += [f'<meta name="citation_technical_report_institution" content="{e(org)}">'
             for org in affiliations(page)]
    rows.append(f'<meta name="citation_language" content="{e(page.get("language", "en"))}">')
    return rows


def scholarly_article(page, date, modified, pdf_url, kw):
    def person(a):
        p = {"@type": "Person", "name": a["name"]}
        if a.get("url"):
            p["url"] = a["url"]
        orgs = a.get("affiliation") or []
        if orgs:
            p["affiliation"] = [{"@type": "Organization", "name": o} for o in orgs]
        links = same_as(a["name"])
        if links:
            p["sameAs"] = links
        return p

    owner = page["authors"][0]
    data = {
        "@context": "https://schema.org",
        "@type": "ScholarlyArticle",
        "headline": page["title"],
        "name": page["title"],
        "description": page["description"],
        "abstract": page.get("summary", ""),
        "url": page["url"],
        "mainEntityOfPage": {"@type": "WebPage", "@id": page["url"]},
        "image": page.get("image", ""),
        "inLanguage": page.get("language", "en"),
        "datePublished": date,
        "dateModified": modified or date,
        "author": [person(a) for a in page["authors"]],
        "publisher": {"@type": "Person", "name": owner["name"],
                      "url": owner.get("url", SITE_URL + "/")},
        "about": [{"@type": "Thing", "name": n} for n in ABOUT],
        "isBasedOn": [
            {"@type": "SoftwareSourceCode", "name": page.get("repo", {}).get("name", ""),
             "codeRepository": CODE_REPO_URL, "url": CODE_REPO_URL,
             "programmingLanguage": "Python", "license": "https://opensource.org/licenses/MIT"},
            {"@type": "SoftwareApplication", "name": "MoE routing predictors",
             "url": HF_MODEL_URL, "applicationCategory": "Machine learning model"},
            {"@type": "Dataset", "name": "MoE routing predictor prompts", "url": HF_DATASET_URL},
        ],
    }
    if kw:
        data["keywords"] = ", ".join(kw)
    if pdf_url:
        data["encoding"] = {"@type": "MediaObject", "contentUrl": pdf_url,
                            "encodingFormat": "application/pdf"}
    return data


def build(blog_dir, blog_url=None, date=None, modified=None, pdf_name=None):
    """Return (head HTML string, list of to-do notes)."""
    page = read_page(blog_dir)
    if blog_url:
        page["url"] = blog_url
    date = date or page.get("date_published") or post_date(blog_dir)
    if not date:
        raise SystemExit("no publication date: set date: in social/homepage_post.md or pass --date")
    date = date[:10]
    modified = (modified or page.get("date_modified") or "")[:10] or None
    pdf_url = page["url"].rstrip("/") + "/" + pdf_name if pdf_name else None
    rows = scholar_tags(page, date, pdf_url)
    payload = json.dumps(scholarly_article(page, date, modified, pdf_url, keywords(blog_dir)),
                         indent=2, ensure_ascii=False).replace("</", "<\\/")
    rows.append(f'<script type="application/ld+json">\n{payload}\n</script>')
    notes = todo(page)
    if not pdf_url:
        notes.append("no report PDF: citation_pdf_url left out (Scholar indexes PDFs far more "
                     "reliably; put the PDF in the same folder as the post)")
    return "\n".join(rows) + "\n", notes


def site_head(seo_head, meta_html, has_header_image=False):
    """Per-page include: seo/out/head.html without what the theme already writes, plus meta_html."""
    keep = []
    if seo_head:
        body = JSONLD_BLOCK.sub("", seo_head)
        for line in body.splitlines():
            if THEME_TAGS.match(line) or (has_header_image and OG_IMAGE.match(line)):
                continue
            if line.strip():
                keep.append(line)
    return "\n".join(keep + [meta_html.rstrip("\n")]) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blog-dir", default=os.environ.get("MOE_BLOG_DIR"),
                    help="the blog folder (default: the MOE_BLOG_DIR environment variable)")
    ap.add_argument("--blog-url", help="override the page URL in seo/page.json")
    ap.add_argument("--date", help="publication date YYYY-MM-DD (default: page.json, then the post)")
    ap.add_argument("--modified", help="dateModified YYYY-MM-DD (default: page.json, then --date)")
    ap.add_argument("--pdf-name", help="file name of the report PDF next to the post page")
    ap.add_argument("--with-seo-head", action="store_true",
                    help="print the full per-page include (seo/out/head.html merged with these tags)")
    ap.add_argument("--out", type=Path, help="write to this file instead of printing")
    a = ap.parse_args()
    if not a.blog_dir or not Path(a.blog_dir).is_dir():
        ap.error("set MOE_BLOG_DIR or pass --blog-dir")
    meta, notes = build(a.blog_dir, a.blog_url, a.date, a.modified, a.pdf_name)
    if a.with_seo_head:
        head = Path(a.blog_dir) / "seo" / "out" / "head.html"
        meta = site_head(head.read_text(encoding="utf-8") if head.exists() else "", meta)
    if a.out:
        a.out.write_text(meta, encoding="utf-8", newline="\n")
        print(f"wrote {a.out}")
    else:
        sys.stdout.write(meta)
    for n in notes:
        print(f"TODO: {n}", file=sys.stderr)


if __name__ == "__main__":
    main()
