import re

_URL = re.compile(r"^(?:https?://)?(?:www\.)?huggingface\.co/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+?)(?:/tree/[^/]+|/)?(?:[?#].*)?$")
_ID = re.compile(r"^([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)$")


def parse_repo(text):
    s = (text or "").strip().rstrip("/")
    m = _URL.match(s) or _ID.match(s)
    if not m:
        raise ValueError(f"not a Hugging Face model URL or org/repo id: {text!r}")
    return f"{m.group(1)}/{m.group(2)}"
