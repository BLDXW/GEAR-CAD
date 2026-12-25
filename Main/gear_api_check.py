"""Explicit two-request, low-cost API smoke test. No VGGT/GPU/real photographs."""
import argparse
import datetime
import getpass
import os
import struct
import sys
import zlib
from pathlib import Path

from astra10 import profile
from correction10 import request_json


def red_square():
    def chunk(name, payload):
        return struct.pack(">I", len(payload)) + name + payload + struct.pack(">I", zlib.crc32(name + payload) & 0xffffffff)
    w = h = 64
    rows = (b"\x00" + b"\xff\x00\x00" * w) * h
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w,h,8,2,0,0,0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--provider", choices=("kimi","openai"), default="kimi")
    ap.add_argument("--model")
    ap.add_argument("--yes", action="store_true", help="Authorize two paid smoke requests without prompt")
    args = ap.parse_args()
    os.environ["GEAR_PROVIDER"] = args.provider
    if args.model: os.environ["GEAR_PROVIDER_MODEL"] = args.model
    # Explicitly test only the official selected endpoint, never stale custom settings.
    os.environ.pop("GEAR_CHAT_URL", None)
    _, model, _, keyvar = profile()
    if not os.getenv(keyvar):
        if not sys.stdin.isatty():
            raise ValueError("Set " + keyvar + " in a private environment first")
        os.environ[keyvar] = getpass.getpass(keyvar + " (hidden): ").strip()
    if not args.yes and input("Send two paid tiny test requests to " + model + "? [y/N] ").strip().lower() != "y":
        return
    os.environ["GEAR_REASONING_EFFORT"] = "low"
    os.environ["GEAR_MAX_OUTPUT"] = "2048"
    os.environ["GEAR_MAX_CALLS"] = "2"
    out = Path.cwd() / ("gear_api_check_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".jsonl")
    os.environ["GEAR_USAGE_LOG"] = str(out)
    result = request_json({"task": "Return JSON only: {\"ok\": true}."}, [], cap=2048)
    if result.get("ok") is not True: raise RuntimeError("Unexpected text reply")
    print("TEXT_API_OK", flush=True)
    result = request_json({"task": "Which color occupies the center of the supplied image? Return JSON with the English color string under key color."}, [red_square()], cap=2048)
    if str(result.get("color","")).strip().lower() != "red": raise RuntimeError("Unexpected image reply")
    print("IMAGE_API_OK", flush=True)
    print("USAGE_LOG", out)

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("API_CHECK_FAILED", type(exc).__name__, str(exc), file=sys.stderr)
        sys.exit(1)
