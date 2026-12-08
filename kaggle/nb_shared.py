"""Code the Kaggle notebook generators paste into their notebooks (as text): Hugging Face set-up and a robust
download from a Hugging Face dataset (HF_DOWNLOAD; needs os and W, the working folder), and the fetch of the official
RDD2022 India release (FETCH_OFFICIAL; also needs zipfile, Path, HF_DATASET, ZIP_NAME and `rf`, rdd_official_fix)."""

HF_SETUP = r'''
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    pass
if not os.environ.get("HF_TOKEN"):
    print("Note: no HF_TOKEN secret is switched on for this notebook (Add-ons > Secrets). The data is public, but "
          "downloads without a token are slower and time out more often.")
# Hugging Face waits only 10 s for data by default; the link from Kaggle is sometimes slower than that
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
'''

HF_DOWNLOAD = r'''
def hf_download(repo, filename, tries=6):
    """hf_hub_download with a long timeout and retries; a failed attempt keeps what it got and the next one resumes."""
    import time
    from huggingface_hub import hf_hub_download, constants
    constants.HF_HUB_DOWNLOAD_TIMEOUT = max(constants.HF_HUB_DOWNLOAD_TIMEOUT, 120)
    constants.HF_HUB_ETAG_TIMEOUT = max(constants.HF_HUB_ETAG_TIMEOUT, 60)
    for attempt in range(1, tries + 1):
        try:
            return hf_hub_download(repo, filename, repo_type="dataset", token=os.environ.get("HF_TOKEN") or None,
                                   local_dir=str(W / "download"))
        except Exception as e:
            if attempt == tries:
                raise RuntimeError(
                    f"Could not download {filename} from {repo} after {tries} attempts ({type(e).__name__}: {e}).\n"
                    "Fixes: (1) Settings > Internet must be on; (2) switch on your HF_TOKEN secret; (3) run again later; "
                    f"or (4) upload {filename} as a Kaggle dataset, add it with '+ Add Input' and run again: this "
                    "notebook finds it in /kaggle/input.") from e
            wait = 15 * attempt
            print(f"download attempt {attempt}/{tries} failed ({type(e).__name__}); trying again in {wait} s "
                  "(it resumes where it stopped)")
            time.sleep(wait)
'''

FETCH_OFFICIAL = HF_DOWNLOAD + r'''

def fetch_official():
    """Folder of the official release (holds train/ and test/): unpacked before, attached in /kaggle/input, or
    downloaded from HF_DATASET."""
    dest = W / "official"
    if any(dest.glob("**/train/annotations/xmls")):
        return rf.find_layout(dest)
    z, inp = None, Path("/kaggle/input")
    if inp.exists():
        for x in sorted(inp.glob("**/train/annotations/xmls")):
            root = x.parents[2]
            if not {"voc", "rectified"} & set(root.parts) and (root / "train" / "images").is_dir():
                print("using the official data attached in", root)
                return root
        zips = sorted(inp.glob("**/" + ZIP_NAME))
        if zips:
            z = zips[0]
            print("using the attached", z)
    if z is None:
        z = hf_download(HF_DATASET, ZIP_NAME)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(dest)
    if str(z).startswith(str(W)):
        os.remove(z)   # free disk
    return rf.find_layout(dest)
'''
