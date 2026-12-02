"""Publishes view/dist/ (python -m view.build first) as the static HF Space hal2k/darwin, created private,
replacing its pages with these. Pages of uncommitted runs stay on this machine.
python -m view.space
"""

from huggingface_hub import HfApi

from darwin import data
from view.build import DIST

SPACE = "hal2k/darwin"
CARD = "---\ntitle: darwin\nsdk: static\napp_file: index.html\n---\n"


def main():
    api = HfApi(token=data.token(True))
    api.create_repo(SPACE, repo_type="space", space_sdk="static", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=SPACE, repo_type="space")
    api.upload_folder(folder_path=DIST, repo_id=SPACE, repo_type="space", ignore_patterns=["*uncommitted*"],
                      delete_patterns=["*.html"], commit_message="pages from view.build")
    print(f"https://huggingface.co/spaces/{SPACE}")


if __name__ == "__main__":
    main()
