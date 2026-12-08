# Zenodo DOI for the Code Repository

Zenodo archives a GitHub release and gives it a DOI. Each release gets a version DOI, and one concept DOI ties all versions together. Cite the concept DOI unless a specific version matters. None of this can happen before the repository is public, so do it after `publish.py` has run the `repo` step.

When the repository has a `.zenodo.json`, Zenodo reads only that file and ignores `CITATION.cff`, so keep the two in agreement (title, authors, affiliations, license, keywords).

## Before Enabling

1. Add ORCID iDs to the creators in `.zenodo.json` once they are known, as `"orcid": "0000-0000-0000-0000"` next to `"name"`. Leave the field out rather than putting in a placeholder, because Zenodo rejects malformed iDs.
2. Check that the blog URL in `related_identifiers` matches the published post (the permalink in the blog's `social/homepage_post.md`).
3. Commit `.zenodo.json` together with the release changes, through the normal hooks.

## Enable the GitHub Integration (Manual)

1. Sign in at https://zenodo.org with "Log in with GitHub", using the DaizeDong GitHub account that owns the repository.
2. Open https://zenodo.org/account/settings/github/ and click "Sync now" if the repository is not listed.
3. Switch on `DaizeDong/moe-routing-predictability`. Only releases made after this switch are archived.
4. To rehearse first, do the same on https://sandbox.zenodo.org. Sandbox DOIs are not real and can be thrown away.

## Make the First Release

1. On GitHub, create the release `v1.0.0` (tag `v1.0.0` on the commit that went public), with a short note that it accompanies the paper "How Predictable Is Expert Routing in MoE Models?" (2026-12-08).
2. Within a few minutes the record appears under https://zenodo.org/account/settings/github/repository/DaizeDong/moe-routing-predictability. Open it and check title, creators, affiliations, license and keywords.
3. Copy the concept DOI (the "Cite all versions" DOI).

## After the DOI Exists

1. `README.md`: add the DOI badge under the title, `[![DOI](https://zenodo.org/badge/DOI/<concept DOI>.svg)](https://doi.org/<concept DOI>)`, and add `doi = {<concept DOI>}` to the BibTeX entry.
2. `CITATION.cff`: add `doi: <concept DOI>` at the top level, and in `preferred-citation` once there is a technical report or arXiv version.
3. `release/hf/MODEL_CARD.md` and `release/hf/DATASET_CARD.md`: add the DOI to the BibTeX entries and push the cards to the Hub.
4. The blog post: add the DOI next to the code link if wanted, and add the arXiv identifier to `.zenodo.json` `related_identifiers` once the report is on arXiv (TODO).
5. Commit and push these through the normal hooks. Later releases get new version DOIs automatically, and the concept DOI stays the same.

## Notes

- Zenodo rejects promotional material and AI-generated content without a research basis. This record is the research code and results behind the paper, which Zenodo accepts.
- Hugging Face Papers accepts only arXiv IDs, so a Zenodo DOI does not create a paper page there.
