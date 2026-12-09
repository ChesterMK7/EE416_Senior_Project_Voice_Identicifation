"""
Downloading models. Shared by the speaker, speech-to-text and text-to-speech loaders.

download()      first working URL from a list -> one file
fetch_archive() a .tar.bz2 of model files -> a folder (keeping only what is wanted)
"""

import contextlib
import os
import shutil
import urllib.request
from pathlib import Path
from timing import log


def download(urls, dest, min_bytes=1_000_000, what="model"):
    """Download the first URL that works to `dest` (via a temp file). Raises RuntimeError."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            log(f"Downloading {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "voice_id/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
                shutil.copyfileobj(resp, f)
            if tmp.stat().st_size < min_bytes:  # an error page, not a model
                raise RuntimeError(f"file too small ({tmp.stat().st_size} bytes)")
            os.replace(tmp, dest)
            return
        except Exception as e:
            errors.append(f"  {url}: {e}")
            with contextlib.suppress(OSError):
                tmp.unlink()
    raise RuntimeError(f"Could not download the {what}:\n" + "\n".join(errors))


def fetch_archive(url, folder, keep):
    """
    Download a .tar.bz2 of model files into `folder` once, keeping only what `keep(name)` accepts
    (the archives also hold float copies and test audio that would waste a small board's disk).

    Everything is unpacked into a staging folder next to `folder` and renamed into place only
    when it is complete, so an interrupted download (power loss, Ctrl+C) can never leave a
    half-filled `folder` that later looks finished.
    """
    import tarfile

    if folder.exists() and any(folder.iterdir()):
        return
    staging = folder.with_name(folder.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)  # left over from an interrupted attempt
    staging.mkdir(parents=True)
    archive = staging / "download.tar.bz2"
    try:
        download([url], archive, what="speech model")
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                parts = Path(member.name).parts[1:]  # drop the archive's top folder
                if member.isfile() and parts and keep("/".join(parts)):
                    target = (staging.joinpath(*parts)).resolve()
                    if staging.resolve() not in target.parents:  # no path tricks
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        archive.unlink()
        shutil.rmtree(folder, ignore_errors=True)  # an empty leftover from an older version
        os.replace(staging, folder)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
