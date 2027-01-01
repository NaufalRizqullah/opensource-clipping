import json
from urllib.request import urlopen

from . import enabled

endpoint = "editor/ready" if enabled() else "health"
with urlopen("http://127.0.0.1:8000/api/" + endpoint, timeout=4) as response:
    if not json.load(response).get("ready", not enabled()):
        raise SystemExit(1)
