# Release

Everything needed to launch the paper "How Predictable Is Expert Routing in MoE Models?" on 2026-12-08 at 15:00 US Eastern, with its blog post, the code, the trained predictors and the prompts. Nothing here is run for real before AMD has cleared the post for publication.

TODO: add the arXiv link to `README.md`, `CITATION.cff`, `.zenodo.json` and both Hugging Face cards once the report is on arXiv.

## One-Click Launch

```bash
python release/publish.py                         # dry run: prints every action, changes nothing
python release/publish.py --yes --amd-approved    # the real launch
```

A live run needs both flags. Without them the script only reads state (repository visibility, the files on disk, a throwaway shallow clone of the site) and prints what it would do.

The steps run in this order:

| Step | What It Does |
|---|---|
| `preflight` | Requires a clean working tree, redraws all figures with `figures/make_all.py`, runs the fleet-guards privacy scan (`pii_guard.py --tree --history`), and pushes any unpushed commits through the normal hooks. |
| `repo` | Checks that `gh` acts as DaizeDong, makes `DaizeDong/moe-routing-predictability` public, sets the description and adds topics. |
| `hf` | Checks the Hugging Face login, runs `release/hf/upload_hf.py` to create or update `DaizeDong/moe-routing-predictors`, and makes that repository public. |
| `site` | Clones `DaizeDong/daizedong.github.io` into a temporary folder, adds the post from the blog's `social/homepage_post.md` and the figures from the blog's `figures/`, and writes a per-page head include. The include is `seo/out/head.html` without the tags the theme's `seo.html` already writes, plus the Google Scholar `citation_*` tags and the ScholarlyArticle JSON-LD from `site_meta.py`. The theme has no per-page head include, so a one-line hook goes into `_layouts/default.html` right after `{% include seo.html %}`. With `--report-pdf` (or `MOE_REPORT_PDF`) the technical report PDF is copied into the post's own folder, which Scholar needs for `citation_pdf_url`. Then it commits and pushes through the site's own hooks. |
| `links` | Puts the blog URL into `README.md`, `CITATION.cff` and the repository's website field, puts the repository and Hugging Face links into the blog source, and rebuilds the blog Markdown and preview. |
| `copy` | Prints the X and Xiaohongshu copy from the blog's `social/` folder with the real URLs filled in. Posting is done by hand. |
| `crosspost` | Only prints the cross-posting plan of `crosspost.py` and the earliest date it allows (the post's `date:` plus 3 days). The files are written later by running `crosspost.py --write` by hand. |

## Resuming

Each step checks the current state before acting. A repository that is already public is left alone, an unchanged file is not rewritten, an empty diff is not committed, and a commit that failed to push is pushed on the next run. After a failure the script prints the command to resume, for example:

```bash
python release/publish.py --yes --amd-approved --from site
python release/publish.py --only copy                       # just print the copy again
```

## Inputs

- The blog folder (from the `MOE_BLOG_DIR` environment variable or `--blog-dir`): `blog_src.md`, `figures/`, `social/homepage_post.md`, `social/homepage_changes.md`, the X and Xiaohongshu copy in `social/`, and `seo/out/head.html`.
- `release/hf/upload_hf.py` for the Hugging Face upload, run on the export folder given by `MOE_HF_EXPORT` or `--hf-export` (one subfolder per predictor, written by `moerp.predict.save_pretrained`). `publish.py` passes only the flags that script declares in its `--help` (`--repo-id` or `--repo`, `--public`, `--yes`, `--amd-approved`).
- Copy, post and head files may use the placeholders `{BLOG_URL}`, `{REPO_URL}` and `{HF_URL}` (single or double braces), which are filled in at launch.
- The technical report PDF for `citation_pdf_url`, from `MOE_REPORT_PDF` or `--report-pdf` (optional, at most 5 MB). Without it the head carries every Scholar tag except `citation_pdf_url`.
- `social/homepage_changes.md` may hold a fenced `json` block with optional settings for the site step: `post_dest`, `figures_dest`, `figure_url_prefix`, `blog_url`, `nav` (menu entries `{"title", "url", "match"}` added when missing), `files` (site path to a file in the blog folder) and `inserts` (a snippet file put once before a marker in a site file, used for the MathJax block in `_layouts/default.html`). Only figures the post references are copied. Without it the post goes to `_posts/<date>-how-predictable-is-moe-routing.md` and the figures to `images/blog/how-predictable-is-moe-routing/`.

## Other Launch Tools

All of these are dry runs unless a flag says otherwise, and none posts anything.

| File | What It Does |
|---|---|
| `site_meta.py` | Builds the Google Scholar tags (`citation_title`, one `citation_author` per author, `citation_publication_date`, `citation_pdf_url`, one `citation_technical_report_institution` per affiliation) and a ScholarlyArticle JSON-LD block with affiliations and `sameAs` profile links, from the blog's `seo/page.json` and the post date. `publish.py` calls it in the `site` step, and running it alone prints the tags. Fill the ORCID entries in `PROFILES` before launch. Links that still contain `PLACEHOLDER` are left out and listed as to-do items. |
| `robots_check.py` | Fetches the site's `robots.txt` and reports whether Googlebot, Bingbot, OAI-SearchBot, GPTBot, Claude-SearchBot, ClaudeBot, PerplexityBot and Google-Extended may fetch the post. `--sitemap` also checks that the post is in the sitemap. Read only. |
| `crosspost.py` | After the canonical post is live, writes `devto.md` (front matter with `canonical_url`, a draft), `hashnode.md` (`originalArticleURL`), `medium.md` (steps for Medium's importer), `linkedin.txt` and `substack.md` (summary and link) to the blog's `social/crosspost/`. It refuses `--write` before the post's date plus `--delay-days` (default and minimum 3) and while the canonical URL does not answer HTTP 200. |
| `hf/MODEL_CARD.md` | Model card for `DaizeDong/moe-routing-predictors`. The front matter sets `library_name`, `pipeline_tag`, the eleven source models with trained predictors as `base_model`, the dataset, tags and license. |
| `hf/DATASET_CARD.md` | Card for the 1,000-prompt dataset `DaizeDong/moe-routing-predictor-prompts`, with a per-source license table to fill in. No script uploads the dataset or makes it public yet. |
| `hf/hf_collection.py` | Creates a private Hugging Face Collection with the predictors and the dataset. `--yes` is required to change anything. |
| `zenodo.md` | Manual steps to switch on the GitHub to Zenodo integration and get a DOI, using `.zenodo.json` in the repository root. |

## Accounts

- `gh` must hold a login for DaizeDong. The script uses that account's token for its own calls only and does not switch the active account.
- The Hugging Face token must be able to write to DaizeDong.
- Git pushes go through each repository's own hooks, and nothing uses `--no-verify`.

## Before the Live Run

- Commit this `release/` folder, since `preflight` requires a clean tree.
- After the site step, wait for GitHub Pages to build and open the blog URL the script printed.
- After the links step, republish the blog preview to its private artifact as the blog README describes.
