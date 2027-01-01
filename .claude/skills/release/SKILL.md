---
name: release
description: Release new benchmark results or page changes to the public. Covers rebuilding results/summary.json, the PR, uploading per-clip outputs to the Hugging Face results dataset, and deploying the leaderboard page (leaderboard.ivrit.ai, on xhost). Use after a model or dataset run finishes, after editing results/models.yaml, results/pricing.yaml, site/datasets.yaml, site/notes.yaml or the page itself, or when asked to publish, upload, deploy or "update the site".
---

# Releasing results and the leaderboard page

There are three public outputs, and each has its own step:

| Output | Built from | Step |
|---|---|---|
| `results/summary.json` and the yaml files on GitHub `main` | `summarize.py` | 2 |
| HF dataset `ivrit-ai/hebrew-asr-bench-results` (per-clip outputs) | `results/<run>/` on this machine (gitignored) | 3 |
| https://leaderboard.ivrit.ai | `summary.json` + `site/` | 4 |

Before each public step (merge, HF upload, xhost push and deploy), ask, naming the step and its target. Approval of one step doesn't cover the next.

## 1. Find what changed

- **New run:** `results/<run>/` has one CSV per set and a `run.json`. Look for sets that are missing or that failed: `run_bench.py` exits 1 and lists them.
- **New model:** it needs entries in `results/models.yaml` and `results/pricing.yaml`. Otherwise its category is `unknown` and it has no price. CLAUDE.md, "Adding an engine", has the full list.
- **New dataset:** it stays `legacy` in `site/datasets.yaml` until every model has run on it.
- **Page text only:** skip to step 2 and leave out `summarize.py`.

## 2. Summary, tests, PR

```bash
python summarize.py          # rebuilds results/summary.json from the raw texts
pytest
python site/build.py         # site/dist/: a missing English text or a broken page fails here
```

Read the new rows before committing:
- WER on each set compared with similar models
- a mean far above its peers: often repetition loops, refusals, or another model's output (`same_as` in models.yaml)
- clip counts compared with `DATASETS` in `run_bench.py`

Report anything odd instead of hiding it. Then commit on a feature branch and open a PR; CI runs pytest. Merge only when asked.

## 3. Per-clip outputs on Hugging Face

The upload is needed when runs were added or rerun. Page-only changes don't need it.

```bash
python publish_results.py --stage publish/                                        # stage only
python publish_results.py --stage publish/ --push ivrit-ai/hebrew-asr-bench-results   # when asked
```

- Staging fails if a local path is left in the files.
- Before pushing, show the size of `publish/` (about 400 MB in Dec 2026) and the number of runs.
- `HF_TOKEN` comes from `.env`, and needs write access to the ivrit-ai org.
- After the upload, check that the dataset viewer still opens each set.

## 4. The leaderboard page

The site is served from a separate git repo that holds only the built files. Its path is `LEADERBOARD_DEPLOY_REPO` in `.env`. Use the script; never run `site/build.py --out` on that repo, because it deletes every file in its target, `.git` included.

```bash
python scripts/deploy_site.py                 # build into a temp folder, list added/changed/removed files
python scripts/deploy_site.py --apply         # copy and commit in the deploy repo (on origin/main only)
```

- **Build from `main` after the merge:** `--apply` refuses a checkout that differs from `origin/main`. Run `git pull` first.
- **Nothing changed:** "changed: 0" means the live site is already current.
- **Removed files:** if the build no longer makes some files, they are kept unless you pass `--remove`. Ask before removing them.

Then, when asked to deploy, run the push command that `--apply` printed, with the full path of the deploy repo. `LEADERBOARD_DEPLOY_REPO` is set only in `.env`, not in the shell:

```bash
git -C "<deploy repo>" -c core.sshCommand="ssh -i ~/.ssh/xhost_ed25519 -o IdentitiesOnly=yes" push xhost main
```

After the push, run the xhost `deploy` tool with project `hebrew-asr-leaderboard`, environment `prod` and ref `main`. Then:

```bash
python scripts/deploy_site.py --check         # live origin == deploy repo HEAD, and both public pages answer 200
```

`--check` reads from the xhost origin (`*.xhostd.app`). Cloudflare in front of leaderboard.ivrit.ai keeps `/assets/` files for up to 4 hours, so a changed image or file without a `?v=` hash can look stale there while the origin is correct. Don't treat that as a failed deploy.

## 5. Report

Tell the user what went out and where:
- the PR and merge commit
- the HF commit, if there was an upload
- the deploy repo commit and the `--check` result

Also tell them what was skipped and why. If the project keeps a status doc, update it.
