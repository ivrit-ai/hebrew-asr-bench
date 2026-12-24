#!/usr/bin/env python3
"""Replace the old Gradio leaderboard Space with the static "moved" notice in this folder.

    python scripts/hf_space_notice/push.py                 # show what would happen, change nothing
    python scripts/hf_space_notice/push.py --push          # upload; needs write access to ivrit-ai

Every file of the Space that is not in this folder is deleted in the same commit (the app, its results and
requirements), so the Space builds as a static page. The old app stays in the Space's git history.
"""

import argparse
from pathlib import Path

SPACE = "ivrit-ai/hebrew-transcription-leaderboard"
HERE = Path(__file__).resolve().parent
FILES = ["README.md", "index.html"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--push", action="store_true", help="Upload; without it, only list the files")
    parser.add_argument("--space", default=SPACE)
    args = parser.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    current = api.list_repo_files(args.space, repo_type="space")
    removed = sorted(f for f in current if f not in FILES and f != ".gitattributes")
    print(f"{args.space}: upload {', '.join(FILES)}; delete {len(removed)} files: {', '.join(removed)}")
    if not args.push:
        print("Nothing changed (pass --push to upload).")
        return
    api.upload_folder(
        folder_path=str(HERE),
        repo_id=args.space,
        repo_type="space",
        allow_patterns=FILES,
        delete_patterns=removed,
        commit_message="Moved to leaderboard.ivrit.ai: replace the app with a static notice",
    )
    print(f"Done: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
