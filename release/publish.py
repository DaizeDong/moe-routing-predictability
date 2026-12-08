"""One-click launch of the MoE routing predictability release.

Run it only after AMD has cleared the post for publication. Without flags it is a dry run:
it reads state (repo visibility, files on disk) and prints every action it would take, and
changes nothing. With --yes --amd-approved it performs the steps in order:

  preflight  redraw the figures, run the fleet-guards privacy scan, require a clean tree
  repo       make DaizeDong/moe-routing-predictability public on GitHub and add topics
  hf         upload the trained predictors to Hugging Face and make that repo public
  site       add the blog post, figures, report PDF and the per-page head (SEO tags, Google
             Scholar citation_* tags, ScholarlyArticle JSON-LD from site_meta.py) to the
             personal site and push
  links      put the blog URL into README.md and CITATION.cff, the repo URL into the blog
  copy       print the X and Xiaohongshu copy with real URLs, for posting by hand
  crosspost  print the cross-posting plan (DEV, Hashnode, Medium, LinkedIn, Substack) and the
             earliest allowed date; it only prints, crosspost.py writes the files later

Every step checks the current state first, so a run that stopped halfway can simply be
started again (or resumed with --from STEP). Nothing is ever posted to social media.

Usage (from anywhere):
  python release/publish.py                         # dry run of all steps
  python release/publish.py --only site,copy        # dry run of some steps
  python release/publish.py --yes --amd-approved    # the real launch
  python release/publish.py --yes --amd-approved --from hf
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

# ---------------------------------------------------------------- fixed names

REPO_ROOT = Path(__file__).resolve().parent.parent
GH_OWNER = "DaizeDong"
CODE_REPO = f"{GH_OWNER}/moe-routing-predictability"
CODE_REPO_URL = f"https://github.com/{CODE_REPO}"
HF_REPO = f"{GH_OWNER}/moe-routing-predictors"
HF_URL = f"https://huggingface.co/{HF_REPO}"
SITE_REPO = f"{GH_OWNER}/daizedong.github.io"
# The ssh host alias makes the clone pick up the DaizeDong commit identity (includeIf hasconfig).
SITE_CLONE_URL = f"git@daizedong:{SITE_REPO}.git"
SITE_URL = "https://daizedong.github.io"
POST_SLUG = "how-predictable-is-moe-routing"

TOPICS = [
    "mixture-of-experts", "moe", "expert-routing", "expert-caching", "expert-offloading",
    "llm-inference", "large-language-models", "routing-prediction",
]
REPO_DESCRIPTION = ("Code, results and trained predictors for the paper "
                    "\"How Predictable Is Expert Routing in MoE Models?\"")

# The private blog folder lives outside this repo; give it with --blog-dir or MOE_BLOG_DIR.
BLOG_DIR = os.environ.get("MOE_BLOG_DIR")

STEPS = ["preflight", "repo", "hf", "site", "links", "copy", "crosspost"]

# Placeholders the copy and post files may use; filled with the real URLs.
PLACEHOLDER = re.compile(r"\{\{?\s*(BLOG|REPO|HF)_URL\s*\}?\}|<(blog|repo|hf)[-_ ]url>", re.I)


class Abort(Exception):
    pass


# ---------------------------------------------------------------- helpers

class Runner:
    """Runs commands for real, or prints them in a dry run."""

    def __init__(self, live, gh_env):
        self.live = live
        self.gh_env = gh_env

    def say(self, msg):
        print(f"  {msg}")

    def act(self, desc, cmd=None, cwd=None, env=None):
        """A state-changing command: printed in a dry run, executed live."""
        shown = f" ({' '.join(str(c) for c in cmd)})" if cmd else ""
        if not self.live:
            print(f"  [dry run] would {desc}{shown}")
            return None
        print(f"  -> {desc}{shown}")
        if cmd is None:
            return None
        # Output is not piped through anything, so hook failures are seen and stop the run.
        res = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env)
        if res.returncode != 0:
            raise Abort(f"command failed with exit code {res.returncode}: {desc}")
        return res

    def read(self, cmd, cwd=None, env=None, check=True):
        """A read-only command, run in dry runs too. Returns stdout."""
        res = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env,
                             capture_output=True, text=True, encoding="utf-8", errors="replace")
        if check and res.returncode != 0:
            raise Abort(f"{' '.join(str(c) for c in cmd[:3])} failed: {res.stderr.strip()[:300]}")
        return res.stdout.strip()

    def gh(self, *args, check=True):
        return self.read(["gh", *args], env=self.gh_env, check=check)


def gh_env_for_owner():
    """Point gh at the DaizeDong account without changing the active account.

    gh can hold several logged-in accounts; the token of the right one is passed through
    GH_TOKEN for this process only and is never printed.
    """
    env = dict(os.environ)
    res = subprocess.run(["gh", "auth", "token", "--user", GH_OWNER],
                         capture_output=True, text=True)
    if res.returncode == 0 and res.stdout.strip():
        env["GH_TOKEN"] = res.stdout.strip()
    return env


def assert_gh_owner(run):
    login = run.gh("api", "user", "--jq", ".login")
    if login != GH_OWNER:
        raise Abort(f"gh is authenticated as {login!r}, expected {GH_OWNER!r}. "
                    f"Run: gh auth login (as {GH_OWNER}) or gh auth switch -u {GH_OWNER}")
    run.say(f"gh account: {login}")


def fill(text, urls):
    def sub(m):
        key = (m.group(1) or m.group(2)).upper()
        return urls[key]
    return PLACEHOLDER.sub(sub, text)


def split_front_matter(text):
    """Return (front matter lines, body). Front matter lines exclude the --- fences."""
    if text.startswith("---"):
        parts = text.split("\n")
        for i in range(1, len(parts)):
            if parts[i].strip() == "---":
                return parts[1:i], "\n".join(parts[i + 1:])
    return [], text


def front_matter_value(lines, key):
    for line in lines:
        m = re.match(rf"^{re.escape(key)}\s*:\s*(.*)$", line)
        if m:
            return m.group(1).strip().strip("'\"")
    return None


def set_front_matter(lines, key, value):
    out = [ln for ln in lines if not re.match(rf"^{re.escape(key)}\s*:", ln)]
    out.append(f'{key}: "{value}"')
    return out


def join_front_matter(lines, body):
    return "---\n" + "\n".join(lines) + "\n---\n" + body


def read_manifest(changes_md):
    """Optional machine-readable settings from a ```json block in homepage_changes.md.

    Recognized keys (all optional): post_dest, figures_dest, figure_url_prefix, blog_url,
    nav (list of {"title", "url", optional "match"} added to the main menu when missing),
    files (map of site path -> path relative to the blog folder, copied with URL placeholders
    filled), inserts (list of {"file", "before", "snippet"}: the snippet file, relative to the
    blog folder, is put just before the first "before" marker in that site file, once).
    """
    if not changes_md.exists():
        return {}
    for block in re.findall(r"```json\s*\n(.*?)```", changes_md.read_text(encoding="utf-8"), re.S):
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return {}


def write_if_changed(path, text, run, label):
    path = Path(path)
    if path.exists() and path.read_text(encoding="utf-8") == text:
        run.say(f"unchanged: {label}")
        return False
    if run.live:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"  -> wrote {label}")
    else:
        print(f"  [dry run] would write {label}")
    return True


def copy_if_changed(src, dst, run, label):
    if dst.exists() and dst.read_bytes() == src.read_bytes():
        return False
    if run.live:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        print(f"  -> copied {label}")
    else:
        print(f"  [dry run] would copy {label}")
    return True


def git_ahead(run, cwd):
    """Commits on HEAD that the upstream does not have (0 when no upstream)."""
    out = run.read(["git", "rev-list", "--count", "@{u}..HEAD"], cwd=cwd, check=False)
    return int(out) if out.isdigit() else 0


# ---------------------------------------------------------------- context

class Context:
    def __init__(self, args, run):
        self.args = args
        self.run = run
        self.blog_dir = Path(args.blog_dir)
        self.social = self.blog_dir / "social"
        self.post_src = self.social / "homepage_post.md"
        self.changes_md = self.social / "homepage_changes.md"
        self.head_html = self.blog_dir / "seo" / "out" / "head.html"
        self.figures = self.blog_dir / "figures"
        self.manifest = read_manifest(self.changes_md)
        self.blog_url = args.blog_url or self.manifest.get("blog_url") or self._derive_blog_url()

    def _derive_blog_url(self):
        # The site uses permalink /:categories/:title/; a permalink in the post wins.
        slug, cats = POST_SLUG, []
        if self.post_src.exists():
            fm, _ = split_front_matter(self.post_src.read_text(encoding="utf-8"))
            permalink = front_matter_value(fm, "permalink")
            if permalink:
                return SITE_URL + "/" + permalink.strip("/") + "/"
            slug = front_matter_value(fm, "slug") or slug
            cat = front_matter_value(fm, "categories") or front_matter_value(fm, "category")
            if cat:
                cats = [c.strip().lower() for c in cat.strip("[]").replace(",", " ").split() if c.strip()]
        return SITE_URL + "/" + "/".join(cats + [slug]) + "/"

    @property
    def urls(self):
        return {"BLOG": self.blog_url, "REPO": CODE_REPO_URL, "HF": HF_URL}


# ---------------------------------------------------------------- steps

def step_preflight(ctx):
    run = ctx.run
    py = sys.executable
    status = run.read(["git", "status", "--porcelain"], cwd=REPO_ROOT)
    if status:
        msg = "working tree is not clean:\n" + status
        if run.live:
            raise Abort(msg + "\ncommit or discard these changes first")
        run.say("WARNING (blocks a live run): " + msg.replace("\n", "\n    "))
    else:
        run.say("working tree clean")
    run.act("redraw all figures", [py, "figures/make_all.py"], cwd=REPO_ROOT)
    guards = run.read(["git", "config", "--get", "fleet.guards"], check=False)
    scanner = Path(guards) / "tools" / "pii_guard.py" if guards else None
    if not scanner or not scanner.exists():
        raise Abort("git config fleet.guards is unset or has no tools/pii_guard.py")
    run.act("run the privacy scan over tree and history",
            [py, scanner, "--tree", "--history"], cwd=REPO_ROOT)
    if run.live and run.read(["git", "status", "--porcelain"], cwd=REPO_ROOT):
        raise Abort("the figure redraw changed tracked files; review and commit them first")
    if run.live and git_ahead(run, REPO_ROOT):
        run.act("push unpushed commits of the code repo", ["git", "push", "origin", "HEAD"],
                cwd=REPO_ROOT)


def step_repo(ctx):
    run = ctx.run
    assert_gh_owner(run)
    vis = run.gh("api", f"repos/{CODE_REPO}", "--jq", ".visibility")
    run.say(f"{CODE_REPO} is {vis}")
    if vis != "public":
        run.act(f"make {CODE_REPO} public",
                ["gh", "repo", "edit", CODE_REPO, "--visibility", "public",
                 "--accept-visibility-change-consequences"], env=run.gh_env)
    have = set(run.gh("api", f"repos/{CODE_REPO}/topics", "--jq", ".names[]").split())
    missing = [t for t in TOPICS if t not in have]
    if missing:
        cmd = ["gh", "repo", "edit", CODE_REPO, "--description", REPO_DESCRIPTION]
        for t in missing:
            cmd += ["--add-topic", t]
        run.act(f"set description and add topics {', '.join(missing)}", cmd, env=run.gh_env)
    else:
        run.say("topics already set")


def step_hf(ctx):
    run = ctx.run
    script = REPO_ROOT / "release" / "hf" / "upload_hf.py"
    if not script.exists():
        raise Abort(f"missing {script}")
    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise Abort("huggingface_hub is not installed: pip install huggingface_hub")
    api = HfApi()
    try:
        who = api.whoami()
    except Exception as e:  # not logged in
        raise Abort(f"not logged in to Hugging Face ({type(e).__name__}); run: hf auth login")
    names = {who.get("name")} | {o.get("name") for o in who.get("orgs", [])}
    if GH_OWNER not in names:
        raise Abort(f"Hugging Face token belongs to {who.get('name')!r}, which cannot write {HF_REPO}")
    run.say(f"Hugging Face account: {who.get('name')}")

    # Pass only the flags the upload script declares.
    export = ctx.args.hf_export
    if not export or not Path(export).is_dir():
        raise Abort("no predictor export folder; export the trained heads with "
                    "moerp.predict.save_pretrained, then set MOE_HF_EXPORT or pass --hf-export")
    helptext = run.read([sys.executable, script, "--help"], cwd=REPO_ROOT, check=False)
    cmd = [sys.executable, script, Path(export).resolve()]
    for flag in ("--repo-id", "--repo"):
        if flag in helptext:
            cmd += [flag, HF_REPO]
            break
    for flag in ("--public", "--yes", "--amd-approved"):
        if flag in helptext:
            cmd.append(flag)
    run.act(f"upload predictors to {HF_REPO}", cmd, cwd=REPO_ROOT)

    if not run.live:
        run.say(f"[dry run] would make {HF_REPO} public if it is private")
        return
    info = api.model_info(HF_REPO)
    if info.private:
        print(f"  -> making {HF_REPO} public")
        api.update_repo_settings(repo_id=HF_REPO, private=False)
    else:
        run.say(f"{HF_REPO} is already public")


def step_site(ctx):
    run = ctx.run
    for p in (ctx.post_src, ctx.changes_md, ctx.figures):
        if not p.exists():
            raise Abort(f"missing {p}")
    m = ctx.manifest
    run.say(f"blog URL: {ctx.blog_url}")
    run.say(f"site changes follow {ctx.changes_md.name}; settings read from it: "
            f"{', '.join(sorted(m)) or 'none (defaults used)'}")

    workdir = Path(tempfile.gettempdir()) / "moe-routing-publish" / "site"
    if workdir.joinpath(".git").exists():
        run.say(f"reusing clone at {workdir}")
        run.read(["git", "fetch", "origin"], cwd=workdir)
        if not git_ahead(run, workdir):
            run.read(["git", "reset", "--hard", "@{u}"], cwd=workdir)
    elif run.live:
        workdir.parent.mkdir(parents=True, exist_ok=True)
        run.act(f"clone {SITE_REPO}", ["git", "clone", SITE_CLONE_URL, workdir])
    else:
        # Dry run: a throwaway shallow clone so the plan below reflects the real site.
        workdir = Path(tempfile.mkdtemp(prefix="moe-site-dry-")) / "site"
        run.say(f"dry run: shallow clone into {workdir} for inspection")
        run.read(["git", "clone", "--depth", "1", SITE_CLONE_URL, workdir])

    # Use the site's own hooks when it tracks a .githooks folder; never bypass them.
    if (workdir / ".githooks").is_dir():
        run.read(["git", "config", "core.hooksPath", ".githooks"], cwd=workdir)

    # Commit identity of the site clone must match the code repo's (both DaizeDong).
    ident = lambda cwd: run.read(["git", "var", "GIT_AUTHOR_IDENT"], cwd=cwd).rsplit(" ", 2)[0]
    if ident(workdir) != ident(REPO_ROOT):
        raise Abort("the site clone resolves a different commit identity than the code repo; "
                    "check the includeIf rules for git@daizedong remotes")

    # 1. Post file. Reuse the existing dated name so reruns do not create a second post.
    fm, body = split_front_matter(fill(ctx.post_src.read_text(encoding="utf-8"), ctx.urls))
    existing = sorted((workdir / "_posts").glob(f"*-{POST_SLUG}.md"))
    post_date = front_matter_value(fm, "date") or date.today().isoformat()
    post_rel = m.get("post_dest") or (existing[0].relative_to(workdir).as_posix() if existing
                                      else f"_posts/{post_date[:10]}-{POST_SLUG}.md")
    fig_dest = m.get("figures_dest", f"images/blog/{POST_SLUG}").strip("/")
    fig_prefix = m.get("figure_url_prefix", "/" + fig_dest + "/")
    body = re.sub(r"(?<![\w/.])(?:\./)?figures/", fig_prefix, body)

    # 2. Per-page head: seo/out/head.html minus what the theme's seo.html already writes, plus
    #    the Google Scholar citation_* tags and ScholarlyArticle JSON-LD from site_meta.py.
    #    The theme has no per-page head include, so a hook goes right after its seo.html include.
    default_path = workdir / "_layouts" / "default.html"
    default_layout = default_path.read_text(encoding="utf-8")
    custom = workdir / "_includes" / "head" / "custom.html"
    hook_line = "{% if page.seo_head %}{% include {{ page.seo_head }} %}{% endif %}"
    supported = "page.seo_head" in default_layout
    if not supported and "head/custom.html" in default_layout and custom.exists():
        text = custom.read_text(encoding="utf-8")
        if hook_line not in text:
            write_if_changed(custom, text.rstrip("\n") + "\n" + hook_line + "\n", run,
                             "_includes/head/custom.html (per-page head hook)")
        supported = True
    seo_include = "{% include seo.html %}"
    if not supported and seo_include in default_layout:
        indent = re.search(r"(?m)^([ \t]*)" + re.escape(seo_include), default_layout).group(1)
        write_if_changed(default_path,
                         default_layout.replace(seo_include, seo_include + "\n" + indent + hook_line, 1),
                         run, "_layouts/default.html (per-page head hook after seo.html)")
        supported = True
    if supported:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import site_meta
        pdf_name = None
        pdf = Path(ctx.args.report_pdf) if ctx.args.report_pdf else None
        if pdf:
            if not pdf.is_file():
                raise Abort(f"report PDF not found: {pdf}")
            if pdf.stat().st_size > 5 * 2**20:
                raise Abort(f"{pdf.name} is over 5 MB, the Google Scholar limit")
            pdf_name = pdf.name
            # Scholar ties a PDF to its page only when both sit in the same folder.
            pdf_rel = ctx.blog_url[len(SITE_URL):].strip("/") + "/" + pdf_name
            copy_if_changed(pdf, workdir / pdf_rel, run, pdf_rel)
        meta, notes = site_meta.build(ctx.blog_dir, ctx.blog_url,
                                      date=front_matter_value(fm, "date"), pdf_name=pdf_name)
        for n in notes:
            run.say(f"TODO: {n}")
        seo_head = (fill(ctx.head_html.read_text(encoding="utf-8"), ctx.urls)
                    if ctx.head_html.exists() else "")
        if not seo_head:
            run.say(f"no {ctx.head_html}; the head include carries only the scholarly tags")
        head_rel = f"seo-pages/{POST_SLUG}.html"
        write_if_changed(workdir / "_includes" / head_rel,
                         site_meta.site_head(seo_head, meta,
                                             has_header_image=any(ln.startswith("header:") for ln in fm)),
                         run, f"_includes/{head_rel} (SEO head, citation_* tags, ScholarlyArticle)")
        fm = set_front_matter(fm, "seo_head", head_rel)
    else:
        run.say("theme has no seo.html include to hook into; per-page head skipped "
                "(title, description and Open Graph come from the post front matter)")

    write_if_changed(workdir / post_rel, join_front_matter(fm, body), run, post_rel)

    # 3. Figures: only the images the post references (the folder also holds PDFs and scripts).
    for src in sorted(ctx.figures.iterdir()):
        if src.suffix.lower() in {".svg", ".png", ".webp", ".jpg"} and src.name in body:
            copy_if_changed(src, workdir / fig_dest / src.name, run, f"{fig_dest}/{src.name}")

    # 4. Extra files and nav entries named in homepage_changes.md.
    for dest, rel in (m.get("files") or {}).items():
        src = ctx.blog_dir / rel
        if not src.exists():
            raise Abort(f"homepage_changes.md names a missing file: {src}")
        write_if_changed(workdir / dest, fill(src.read_text(encoding="utf-8"), ctx.urls), run, dest)
    nav_file = workdir / "_data" / "navigation.yml"
    for item in m.get("nav") or []:
        nav = nav_file.read_text(encoding="utf-8")
        if f'title: "{item["title"]}"' in nav:
            continue
        lines = nav.split("\n")
        start = next(i for i, ln in enumerate(lines) if ln.startswith("main:"))
        end = next((i for i in range(start + 1, len(lines))
                    if lines[i] and not lines[i].startswith((" ", "#"))), len(lines))
        while end > start + 1 and not lines[end - 1].strip():
            end -= 1
        entry = ["", f'  - title: "{item["title"]}"']
        if item.get("match"):
            entry.append(f'    match: {item["match"]}')
        entry.append(f'    url: {item["url"]}')
        write_if_changed(nav_file, "\n".join(lines[:end] + entry + lines[end:]), run,
                         f'_data/navigation.yml (menu entry "{item["title"]}")')

    for ins in m.get("inserts") or []:
        target, snippet = workdir / ins["file"], ctx.blog_dir / ins["snippet"]
        if not snippet.exists():
            raise Abort(f"homepage_changes.md names a missing snippet: {snippet}")
        text, add = target.read_text(encoding="utf-8"), snippet.read_text(encoding="utf-8")
        if add.strip() in text:
            run.say(f"unchanged: {ins['file']} (already has {snippet.name})")
            continue
        if ins["before"] not in text:
            raise Abort(f"{ins['file']} has no {ins['before']!r} to insert {snippet.name} before")
        write_if_changed(target, text.replace(ins["before"], add.rstrip("\n") + "\n" + ins["before"], 1),
                         run, f"{ins['file']} (insert {snippet.name})")

    # 5. Commit and push through the site's normal hooks.
    if not run.live:
        run.say("[dry run] would commit 'Add blog post on MoE routing predictability' and push")
        return
    run.read(["git", "add", "-A"], cwd=workdir)
    if run.read(["git", "status", "--porcelain"], cwd=workdir):
        run.act("commit the post", ["git", "commit", "-m",
                                    "Add blog post on MoE routing predictability"], cwd=workdir)
    else:
        run.say("site already contains the post")
    if git_ahead(run, workdir):
        run.act("push the site", ["git", "push", "origin", "HEAD"], cwd=workdir)
    run.say(f"GitHub Pages builds in a minute or two; then open {ctx.blog_url}")


def step_links(ctx):
    run = ctx.run
    blog = ctx.blog_url

    # Code repo: README, CITATION.cff, repository homepage.
    readme = REPO_ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    new = re.sub(r"(?m)^Blog post: .*$", f"Blog post: <{blog}>", text, count=1)
    new = new.replace("  url    = {https://github.com/DaizeDong/moe-routing-predictability}",
                      f"  url    = {{{blog}}}")
    changed = write_if_changed(readme, new, run, "README.md (blog link, BibTeX url)")
    cff = REPO_ROOT / "CITATION.cff"
    text = cff.read_text(encoding="utf-8")
    if re.search(r"(?m)^url:", text):
        new = re.sub(r"(?m)^url:.*$", f'url: "{blog}"', text)
    else:
        new = re.sub(r"(?m)^(repository-code:.*)$", rf'\1\nurl: "{blog}"', text)
    changed |= write_if_changed(cff, new, run, "CITATION.cff (url)")

    if run.live:
        if run.read(["git", "status", "--porcelain", "README.md", "CITATION.cff"], cwd=REPO_ROOT):
            run.act("commit the links", ["git", "commit", "-m", "Link the published blog post",
                                         "README.md", "CITATION.cff"], cwd=REPO_ROOT)
        if git_ahead(run, REPO_ROOT):
            run.act("push the code repo", ["git", "push", "origin", "HEAD"], cwd=REPO_ROOT)
    elif changed:
        run.say("[dry run] would commit 'Link the published blog post' and push")
    if run.live:
        assert_gh_owner(run)
        if run.gh("api", f"repos/{CODE_REPO}", "--jq", ".homepage") != blog:
            run.act("set the repository website to the blog URL",
                    ["gh", "repo", "edit", CODE_REPO, "--homepage", blog], env=run.gh_env)
    else:
        run.say(f"[dry run] would set the {CODE_REPO} website field to {blog}")

    # Blog source: replace the draft line with code and predictor links, then rebuild.
    src = ctx.blog_dir / "blog_src.md"
    text = src.read_text(encoding="utf-8")
    link_line = (f"*Code and results: [{CODE_REPO}]({CODE_REPO_URL}). "
                 f"Trained predictors: [{HF_REPO}]({HF_URL}).*")
    if CODE_REPO_URL in text:
        run.say("blog_src.md already links the code repo")
    else:
        if "*Draft, not yet published.*" in text:
            new = text.replace("*Draft, not yet published.*", link_line, 1)
        else:
            title_end = text.index("\n") + 1
            new = text[:title_end] + "\n" + link_line + "\n" + text[title_end:]
        write_if_changed(src, new, run, "blog_src.md (code and predictor links)")
    py = sys.executable
    run.act("rebuild the numbered Markdown",
            [py, "number_refs.py", "blog_src.md", "how-predictable-is-moe-routing.md"],
            cwd=ctx.blog_dir)
    run.act("rebuild the preview", [py, "build_preview.py", "preview.html"], cwd=ctx.blog_dir)
    run.say("then republish preview.html to its private artifact (see the blog README)")


def step_copy(ctx):
    if not ctx.social.exists():
        raise Abort(f"missing {ctx.social}")
    files = [p for p in sorted(ctx.social.iterdir())
             if p.is_file() and p.suffix in {".md", ".txt"} and not p.name.startswith("homepage_")]
    if not files:
        raise Abort(f"no copy files in {ctx.social}")
    print("\n  Post these by hand. Nothing is posted automatically.\n")
    for p in files:
        print("=" * 72)
        print(f"  {p.name}")
        print("=" * 72)
        text = fill(p.read_text(encoding="utf-8"), ctx.urls)
        print(text.rstrip() + "\n")
        left = re.findall(r"\{\{?\s*[A-Z]+_URL\s*\}?\}|<[a-z]+[-_ ]url>", text, re.I)
        if left:
            print(f"  NOTE: unfilled placeholders in {p.name}: {sorted(set(left))}\n")


def step_crosspost(ctx):
    """Print only: what crosspost.py would write and when it may run."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import crosspost
    for line in crosspost.plan_lines(ctx.blog_dir, ctx.blog_url):
        ctx.run.say(line)


STEP_FUNCS = {"preflight": step_preflight, "repo": step_repo, "hf": step_hf,
              "site": step_site, "links": step_links, "copy": step_copy,
              "crosspost": step_crosspost}


# ---------------------------------------------------------------- main

def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # the copy is Chinese and uses U+2212
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yes", action="store_true", help="actually perform the steps")
    ap.add_argument("--amd-approved", action="store_true",
                    help="confirm that AMD has cleared the post for publication")
    ap.add_argument("--only", help=f"comma-separated steps to run, from {','.join(STEPS)}")
    ap.add_argument("--from", dest="start", choices=STEPS, help="resume from this step")
    ap.add_argument("--blog-dir", default=BLOG_DIR,
                    help="the blog folder (default: the MOE_BLOG_DIR environment variable)")
    ap.add_argument("--hf-export", default=os.environ.get("MOE_HF_EXPORT"),
                    help="folder of exported predictor heads for upload_hf.py "
                         "(default: the MOE_HF_EXPORT environment variable)")
    ap.add_argument("--blog-url", help="override the derived URL of the post on the site")
    ap.add_argument("--report-pdf", default=os.environ.get("MOE_REPORT_PDF"),
                    help="technical report PDF to place next to the post for citation_pdf_url "
                         "(default: the MOE_REPORT_PDF environment variable)")
    args = ap.parse_args()

    if not args.blog_dir or not Path(args.blog_dir).is_dir():
        ap.error("set MOE_BLOG_DIR or pass --blog-dir to the private blog folder")
    if args.yes != args.amd_approved:
        ap.error("a live run needs both --yes and --amd-approved; give neither for a dry run")
    live = args.yes and args.amd_approved

    steps = STEPS[STEPS.index(args.start):] if args.start else list(STEPS)
    if args.only:
        wanted = [s.strip() for s in args.only.split(",") if s.strip()]
        unknown = [s for s in wanted if s not in STEPS]
        if unknown:
            ap.error(f"unknown steps: {unknown}")
        steps = [s for s in steps if s in wanted]

    run = Runner(live, gh_env_for_owner())
    ctx = Context(args, run)
    print(f"{'LIVE RUN' if live else 'DRY RUN (nothing is changed)'}: {', '.join(steps)}")
    print(f"blog URL: {ctx.blog_url}\nrepo URL: {CODE_REPO_URL}\nHF URL:   {HF_URL}")
    for name in steps:
        print(f"\n[{name}]")
        try:
            STEP_FUNCS[name](ctx)
        except Abort as e:
            print(f"  STOPPED: {e}")
            if live:
                print(f"  fix the cause, then resume with: python release/publish.py "
                      f"--yes --amd-approved --from {name}")
                sys.exit(1)
    print("\ndone" if live else "\ndry run finished; rerun with --yes --amd-approved to launch")


if __name__ == "__main__":
    main()
