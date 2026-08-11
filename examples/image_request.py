#!/usr/bin/env python3
"""Send one local image to a running Mage-VL llama-server."""

import argparse
import base64
import json
import mimetypes
import urllib.request


parser = argparse.ArgumentParser()
parser.add_argument("image")
parser.add_argument("question", nargs="?", default="Describe this image.")
parser.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
args = parser.parse_args()

mime = mimetypes.guess_type(args.image)[0] or "image/jpeg"
with open(args.image, "rb") as image_file:
    encoded = base64.b64encode(image_file.read()).decode("ascii")

payload = {
    "model": "mage-vl",
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": args.question},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
        ],
    }],
    "temperature": 0,
    "max_tokens": 256,
}
request = urllib.request.Request(
    args.url,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=300) as response:
    result = json.load(response)
print(result["choices"][0]["message"]["content"])
