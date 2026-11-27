"""The HF dataset of results. Committed runs in out/ go up as <input>/<op>/<date>-<commit>/ with
runs.jsonl at the root; runs named 'uncommitted' never leave this machine.
python -m darwin.data   indexes out/, merging the dataset's runs.jsonl, and uploads.
"""

import os

from huggingface_hub import HfApi, snapshot_download

from darwin import runlog

DATASET = "hal2k/darwin-data"
CACHE = os.path.expanduser("~/.cache/darwin")


def token(write):
    """HF_TOKEN from the environment (Lambda), else the matching key of .env (here)."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    rows = (l.strip().split("=", 1) for l in open(f"{runlog.ROOT}/.env") if "=" in l)
    return {k: v.strip("\"'") for k, v in rows}["HF_W_KEY_ONE" if write else "HF_R_KEY_ONE"]


def push():
    api = HfApi(token=token(True))
    if api.file_exists(DATASET, "runs.jsonl", repo_type="dataset"):
        api.hf_hub_download(DATASET, "runs.jsonl", repo_type="dataset", local_dir=f"{runlog.ROOT}/out")
    runlog.index()
    api.upload_folder(folder_path=f"{runlog.ROOT}/out", repo_id=DATASET, repo_type="dataset",
                      ignore_patterns=["**/uncommitted/**"], commit_message=f"runs of {runlog.RUN}")


def fetch():
    """The dataset as it is now, in ~/.cache/darwin."""
    return snapshot_download(DATASET, repo_type="dataset", local_dir=CACHE, token=token(False))


if __name__ == "__main__":
    push()
