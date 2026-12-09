"""Push backdoored LLM checkpoints to a PRIVATE HF repo (mirrors WaveletBackdoor/experiments/hf_upload.py)."""
import os, glob
from .common import load_token

REPO = os.environ.get("HF_WEIGHTS_REPO", "shadid113/ptrojan-repro")


def push(local_path, subdir="implants"):
    if os.environ.get("PT_HF_PUSH", "1") == "0":
        return
    tok = load_token()
    if not tok or not os.path.exists(local_path):
        print(f"[hf] skip (token={bool(tok)}, exists={os.path.exists(local_path)})", flush=True)
        return
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(REPO, repo_type="model", private=True, exist_ok=True, token=tok)
        dest = f"{subdir}/{os.path.basename(local_path)}"
        mb = os.path.getsize(local_path) / 1e6
        print(f"[hf] uploading {os.path.basename(local_path)} ({mb:.0f} MB) -> {REPO}/{dest}", flush=True)
        api.upload_file(path_or_fileobj=local_path, path_in_repo=dest,
                        repo_id=REPO, repo_type="model", token=tok)
        print(f"[hf] done -> {REPO}/{dest}", flush=True)
    except Exception as e:
        print(f"[hf] push failed (non-fatal): {repr(e)[:140]}", flush=True)


def sync_all(ckpt_glob="runs/ckpt/*.pt", subdir="implants"):
    for f in sorted(glob.glob(ckpt_glob)):
        push(f, subdir)


if __name__ == "__main__":
    import sys
    sync_all(*(sys.argv[1:] or []))
