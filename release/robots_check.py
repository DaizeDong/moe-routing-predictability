#!/usr/bin/env python3
"""Check that the personal site lets search and AI crawlers read the blog post.

Fetches https://daizedong.github.io/robots.txt and reports, for each crawler below, whether
it may fetch the site root and the post URL. A missing robots.txt (HTTP 404) allows
everything. It also lists the Sitemap lines and, with --sitemap, whether the post URL is in
the sitemap. Read only; it changes nothing. Exits 1 when any crawler is blocked from the post.

    python release/robots_check.py
    python release/robots_check.py --url https://daizedong.github.io/posts/2026/12/moe-routing-predictability/ --sitemap
"""
import argparse
import sys
import urllib.error
import urllib.request
import urllib.robotparser
from urllib.parse import urlparse

SITE_URL = "https://daizedong.github.io"
POST_URL = SITE_URL + "/posts/2026/12/moe-routing-predictability/"

# User-agent tokens as each operator documents them.
CRAWLERS = [
    ("Googlebot", "Google Search"),
    ("Bingbot", "Bing Search (also feeds Copilot)"),
    ("OAI-SearchBot", "ChatGPT search"),
    ("GPTBot", "OpenAI model training"),
    ("Claude-SearchBot", "Claude search"),
    ("ClaudeBot", "Anthropic model training"),
    ("PerplexityBot", "Perplexity search"),
    ("Google-Extended", "Gemini training and grounding (not a separate crawler)"),
]


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "robots-check/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default=SITE_URL, help=f"site root (default {SITE_URL})")
    ap.add_argument("--url", default=POST_URL, help="post URL to test (default: the planned permalink)")
    ap.add_argument("--sitemap", action="store_true", help="also check that the post URL is in the sitemap")
    a = ap.parse_args()

    robots_url = a.site.rstrip("/") + "/robots.txt"
    status, text = fetch(robots_url)
    print(f"{robots_url}: HTTP {status}")
    rp = urllib.robotparser.RobotFileParser()
    if status == 200:
        rp.parse(text.splitlines())
        for line in text.splitlines():
            print(f"  | {line}")
    elif status in (401, 403):
        rp.disallow_all = True
        print("  robots.txt is forbidden: crawlers treat the whole site as disallowed")
    elif 400 <= status < 500:
        rp.allow_all = True
        print("  no robots.txt: everything is allowed")
    else:
        sys.exit(f"  cannot judge: robots.txt answered HTTP {status}")

    path = urlparse(a.url).path or "/"
    blocked = []
    print(f"\n{'Crawler':18s} {'/':8s} {path:50s} Purpose")
    for agent, purpose in CRAWLERS:
        root = rp.can_fetch(agent, a.site.rstrip("/") + "/")
        post = rp.can_fetch(agent, a.url)
        if not post:
            blocked.append(agent)
        print(f"{agent:18s} {'allowed' if root else 'BLOCKED':8s} {'allowed' if post else 'BLOCKED':50s} {purpose}")

    maps = rp.site_maps() or []
    print(f"\nsitemaps declared: {', '.join(maps) if maps else 'none'}")
    if a.sitemap:
        sm = maps[0] if maps else a.site.rstrip("/") + "/sitemap.xml"
        st, xml = fetch(sm)
        found = a.url in xml or a.url.rstrip("/") in xml
        print(f"{sm}: HTTP {st}; post URL {'listed' if found else 'NOT listed (expected before launch)'}")

    if blocked:
        print(f"\nblocked from the post: {', '.join(blocked)}")
        sys.exit(1)
    print("\nall listed crawlers may fetch the post")


if __name__ == "__main__":
    main()
