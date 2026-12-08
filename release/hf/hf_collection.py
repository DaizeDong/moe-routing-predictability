#!/usr/bin/env python3
"""Create a private Hugging Face Collection with the routing predictors and the prompt dataset.

By default this is a dry run: it prints the collection and its items and checks (read only)
whether each repository exists. --yes creates the collection as private, or reuses an
existing one with the same title, and adds the items that are missing. Make it public on the
Hub (or with --public at creation) only after the post is cleared for publication.

    python release/hf/hf_collection.py                  # dry run
    python release/hf/hf_collection.py --yes            # create or update, private

Authentication uses the usual huggingface_hub login (hf auth login or HF_TOKEN).
"""
import argparse

NAMESPACE = "DaizeDong"
TITLE = "How Predictable Is Expert Routing in MoE Models?"
DESCRIPTION = ("Trained expert-routing predictors and the 1,000 prompts from the paper "
               "by Daize Dong, Ximeng Sun, Shwai He, Huanwei Di, Ang Li, Hongyi Wang and Jiang Liu "
               "(AMD, Rutgers University and University of Maryland).")
ITEMS = [
    ("DaizeDong/moe-routing-predictors", "model",
     "Trained predictors that score the experts of every MoE layer N steps ahead."),
    ("DaizeDong/moe-routing-predictor-prompts", "dataset",
     "The 1,000 prompts used to measure the ceiling by forking."),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--namespace", default=NAMESPACE, help=f"user or organization (default {NAMESPACE})")
    ap.add_argument("--public", action="store_true", help="create the collection public (default: private)")
    ap.add_argument("--yes", action="store_true", help="actually create or update; without it this is a dry run")
    a = ap.parse_args()

    from huggingface_hub import HfApi
    api = HfApi()
    print(f"collection: {TITLE!r} in {a.namespace} ({'public' if a.public else 'private'} if created)")
    try:
        who = api.whoami()["name"]
    except Exception as e:
        who = None
        print(f"  not logged in to Hugging Face ({type(e).__name__}); private repos cannot be checked")
    else:
        print(f"  Hugging Face account: {who}")

    existing = None
    if who:
        try:
            existing = next((c for c in api.list_collections(owner=a.namespace, limit=100)
                             if c.title == TITLE), None)
        except Exception as e:
            print(f"  could not list collections ({type(e).__name__})")
    print(f"  {'exists: ' + existing.slug if existing else 'does not exist yet' if who else 'existence unknown'}")
    have = set()
    if existing:
        have = {i.item_id for i in api.get_collection(existing.slug).items}

    for repo_id, kind, note in ITEMS:
        try:
            found = api.repo_exists(repo_id, repo_type=kind)
        except Exception as e:
            found = f"unknown ({type(e).__name__})"
        state = "already in collection" if repo_id in have else "to add"
        print(f"  {kind:8s} {repo_id:40s} repo exists: {found}; {state}")

    if not a.yes:
        print("\ndry run: nothing created (add --yes to create or update)")
        return
    if not who:
        raise SystemExit("log in first: hf auth login")
    if existing:
        slug = existing.slug
    else:
        slug = api.create_collection(title=TITLE, namespace=a.namespace, description=DESCRIPTION,
                                     private=not a.public, exists_ok=True).slug
        print(f"created {slug}")
    for repo_id, kind, note in ITEMS:
        if repo_id in have:
            continue
        if not api.repo_exists(repo_id, repo_type=kind):
            print(f"skipped {repo_id}: the repository does not exist yet; rerun after uploading it")
            continue
        api.add_collection_item(slug, item_id=repo_id, item_type=kind, note=note, exists_ok=True)
        print(f"added {repo_id}")
    print(f"https://huggingface.co/collections/{slug}")


if __name__ == "__main__":
    main()
