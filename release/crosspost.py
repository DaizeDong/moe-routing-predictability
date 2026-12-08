#!/usr/bin/env python3
"""Cross-posting files for the blog post, made only after the canonical post is live.

The personal site stays the only canonical copy. Platforms that can point a canonical link
back get the full text; the rest get a summary and the link:

  devto.md        full text, front matter with canonical_url, published: false (a draft)
  hashnode.md     full text, front matter with originalArticleURL (the "Are you
                  republishing?" field; the Hashnode API needs Pro)
  medium.md       steps for Medium's "Import a story", which sets the canonical link itself
  linkedin.txt    plain-text summary post with the link (LinkedIn has no canonical field)
  substack.md     short summary with the link (Substack has no canonical field)

Google treats a cross-domain canonical as a hint only, so the copies must wait until the
canonical page is indexed. The script refuses to write before the canonical publication date
plus --delay-days (default 3, never less than 3) and, unless --no-live-check is given, until
the canonical URL answers HTTP 200. Nothing is posted anywhere; the files are pasted or
imported by hand. Without --write this is a dry run that prints the plan.

    python release/crosspost.py --blog-dir <blog folder>                  # dry run
    python release/crosspost.py --blog-dir <blog folder> --write          # write the files
    python release/crosspost.py --blog-dir <blog folder> --delay-days 7 --write
"""
import argparse
import json
import os
import re
import sys
import urllib.request
from datetime import date, timedelta
from pathlib import Path

SITE_URL = "https://daizedong.github.io"
CODE_REPO_URL = "https://github.com/DaizeDong/moe-routing-predictability"
HF_URL = "https://huggingface.co/DaizeDong/moe-routing-predictors"
MIN_DELAY_DAYS = 3
DEVTO_TAGS = ["machinelearning", "llm", "deeplearning", "research"]  # DEV allows four
HASHNODE_TAGS = ["machine-learning", "llm", "deep-learning", "research"]
FILES = ["devto.md", "hashnode.md", "medium.md", "linkedin.txt", "substack.md"]

PLACEHOLDER = re.compile(r"\{\{?\s*(BLOG|REPO|HF)_URL\s*\}?\}|<(blog|repo|hf)[-_ ]url>", re.I)


def split_front_matter(text):
    if text.startswith("---"):
        lines = text.split("\n")
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                return lines[1:i], "\n".join(lines[i + 1:])
    return [], text


def fm_value(lines, key):
    for ln in lines:
        m = re.match(rf"^{re.escape(key)}\s*:\s*(.*)$", ln)
        if m:
            return m.group(1).strip().strip("'\"")
    return None


def load(blog_dir, blog_url=None):
    blog_dir = Path(blog_dir)
    post = blog_dir / "social" / "homepage_post.md"
    page_json = blog_dir / "seo" / "page.json"
    for p in (post, page_json):
        if not p.exists():
            raise SystemExit(f"missing {p}")
    fm, body = split_front_matter(post.read_text(encoding="utf-8"))
    page = json.loads(page_json.read_text(encoding="utf-8"))
    permalink = fm_value(fm, "permalink")
    url = blog_url or (SITE_URL + "/" + permalink.strip("/") + "/" if permalink else page["url"])
    published = fm_value(fm, "date")
    return {"title": fm_value(fm, "title") or page["title"], "url": url, "page": page,
            "body": body, "published": published[:10] if published else None}


def earliest(published, delay_days):
    return date.fromisoformat(published) + timedelta(days=delay_days)


def absolute(body, urls):
    body = PLACEHOLDER.sub(lambda m: urls[(m.group(1) or m.group(2)).upper()], body)
    # Root-relative links and images become absolute site URLs.
    return re.sub(r"(\]\()(/[^)\s]*)", lambda m: m.group(1) + SITE_URL + m.group(2), body)


def convert_math(body, display_open, display_close, inline):
    """The post writes display math as $$ lines and inline math as $$...$$ inside a line."""
    out, in_block = [], False
    for line in body.split("\n"):
        if line.strip() == "$$":
            out.append(display_close if in_block else display_open)
            in_block = not in_block
        elif in_block:
            out.append(line)
        else:
            out.append(re.sub(r"\$\$(.+?)\$\$", lambda m: inline(m.group(1)), line))
    return "\n".join(out)


def origin_note(d):
    return f"*This post was first published on [{SITE_URL.split('//')[1]}]({d['url']}).*\n\n"


def devto(d, body):
    text = convert_math(body, "{% katex %}", "{% endkatex %}",
                        lambda x: "{% katex inline %}" + x + "{% endkatex %}")
    fm = ["---", f'title: "{d["title"]}"', "published: false",
          f'description: "{d["page"]["description"]}"', f"tags: {', '.join(DEVTO_TAGS)}",
          f"canonical_url: {d['url']}"]
    if d["page"].get("image"):
        fm.append(f"cover_image: {d['page']['image']}")
    return "\n".join(fm + ["---", ""]) + origin_note(d) + text.lstrip("\n")


def hashnode(d, body):
    text = convert_math(body, "$$", "$$", lambda x: "$" + x + "$")
    fm = ["---", f'title: "{d["title"]}"', f'subtitle: "{d["page"]["description"]}"',
          f"tags: {', '.join(HASHNODE_TAGS)}", f"originalArticleURL: {d['url']}",
          f"cover: {d['page'].get('image', '')}", "---", ""]
    return "\n".join(fm) + origin_note(d) + text.lstrip("\n")


def medium(d):
    return f"""# Medium Import for "{d['title']}"

Medium sets the canonical link only through its importer (or the "originally published
elsewhere" setting), so do not paste the text.

1. Open https://medium.com/p/import while signed in.
2. Paste the canonical URL: {d['url']}
3. Click Import. Medium adds rel="canonical" pointing to the URL above and backdates the story
   to the original publication date ({d['published']}).
4. Medium renders no LaTeX. Check every equation in the draft; replace a broken one with a
   screenshot of the rendered equation from the site, or with a sentence and a link to the
   section on the site.
5. Check that all figures came through (Medium may drop SVG images; upload the PNG export
   instead).
6. Add up to five tags, for example Machine Learning, LLM, Deep Learning, Research,
   Mixture of Experts.
7. Publish, then view the page source and confirm that <link rel="canonical"> points to
   {d['url']}.
"""


def summary_points(d, n=3):
    return d["page"].get("findings", [])[:n]


def linkedin(d):
    points = "\n".join(f"- {p}" for p in summary_points(d))
    return (f"New blog post: {d['title']}\n\n{d['page'].get('summary', d['page']['description'])}\n\n"
            f"Main findings:\n{points}\n\n"
            f"Full post with the model, the error analysis and the experimental setup: {d['url']}\n"
            f"Code and results: {CODE_REPO_URL}\n")


def substack(d):
    points = "\n".join(f"- {p}" for p in summary_points(d))
    return (f"# {d['title']}\n\n{d['page'].get('summary', d['page']['description'])}\n\n"
            f"{points}\n\n"
            f"The full post, with the formal model, the error analysis and the experimental setup, "
            f"is on my site: [{d['title']}]({d['url']}).\n\n"
            f"Code and results: [{CODE_REPO_URL.split('github.com/')[1]}]({CODE_REPO_URL}).\n")


def render(d):
    body = absolute(d["body"], {"BLOG": d["url"], "REPO": CODE_REPO_URL, "HF": HF_URL})
    return {"devto.md": devto(d, body), "hashnode.md": hashnode(d, body), "medium.md": medium(d),
            "linkedin.txt": linkedin(d), "substack.md": substack(d)}


def gate(d, delay_days, today):
    """(ok, message) for the date rule."""
    if not d["published"]:
        return False, "no date: in social/homepage_post.md, so the canonical publication date is unknown"
    first = earliest(d["published"], delay_days)
    if today < first:
        return False, (f"too early: canonical post dated {d['published']}, cross-posting allowed "
                       f"from {first} ({delay_days} days later); today is {today}")
    return True, f"date rule met: canonical {d['published']}, allowed from {first}, today {today}"


def is_live(url):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "crosspost-check/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status == 200, f"HTTP {r.status}"
    except Exception as e:  # HTTPError, URLError, timeouts
        return False, f"{type(e).__name__}: {e}"


def plan_lines(blog_dir, blog_url=None, delay_days=MIN_DELAY_DAYS, out_dir=None):
    """Plan as printable lines; used by publish.py (crosspost step), which only prints."""
    d = load(blog_dir, blog_url)
    ok, msg = gate(d, delay_days, date.today())
    out_dir = Path(out_dir or Path(blog_dir) / "social" / "crosspost")
    lines = [f"canonical URL: {d['url']}", msg]
    for name, text in render(d).items():
        lines.append(f"would write {out_dir / name} ({len(text):,} characters)")
    lines.append("after the date and once Google has indexed the canonical page, run: "
                 "python release/crosspost.py --write")
    lines.append("then post by hand: DEV draft from devto.md, Hashnode draft from hashnode.md, "
                 "Medium import per medium.md, LinkedIn from linkedin.txt, Substack from substack.md")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blog-dir", default=os.environ.get("MOE_BLOG_DIR"),
                    help="the blog folder (default: the MOE_BLOG_DIR environment variable)")
    ap.add_argument("--blog-url", help="override the canonical URL derived from the post permalink")
    ap.add_argument("--published", help="canonical publication date YYYY-MM-DD (default: the post's date:)")
    ap.add_argument("--delay-days", type=int, default=MIN_DELAY_DAYS,
                    help=f"days to wait after the canonical date (default and minimum {MIN_DELAY_DAYS})")
    ap.add_argument("--today", help="pretend today is YYYY-MM-DD (for checking the plan)")
    ap.add_argument("--no-live-check", action="store_true", help="skip the HTTP 200 check of the canonical URL")
    ap.add_argument("--out", type=Path, help="output folder (default: <blog-dir>/social/crosspost)")
    ap.add_argument("--write", action="store_true", help="write the files; without it this is a dry run")
    a = ap.parse_args()
    if not a.blog_dir or not Path(a.blog_dir).is_dir():
        ap.error("set MOE_BLOG_DIR or pass --blog-dir")
    if a.delay_days < MIN_DELAY_DAYS:
        ap.error(f"--delay-days must be at least {MIN_DELAY_DAYS}")

    d = load(a.blog_dir, a.blog_url)
    if a.published:
        d["published"] = a.published
    today = date.fromisoformat(a.today) if a.today else date.today()
    out = a.out or Path(a.blog_dir) / "social" / "crosspost"
    files = render(d)

    print(f"canonical URL: {d['url']}")
    ok, msg = gate(d, a.delay_days, today)
    print(msg)
    if not a.no_live_check:
        live, status = is_live(d["url"])
        print(f"canonical page: {status}")
        ok = ok and live
    for name, text in files.items():
        print(f"{'write' if a.write else 'would write'} {out / name} ({len(text):,} characters)")
    if not a.write:
        print("\ndry run: nothing written" + ("" if ok else " (and --write would be refused now)"))
        return
    if not ok:
        sys.exit("refused: the canonical post is not live yet or the delay has not passed")
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {len(files)} files to {out}; nothing was posted")


if __name__ == "__main__":
    main()
