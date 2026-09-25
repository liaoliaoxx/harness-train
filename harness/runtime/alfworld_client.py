#!/usr/bin/env python3

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path


def read_endpoint():
    path = Path(__file__).with_name(".alfworld_endpoint.json")
    return json.loads(path.read_text(encoding="utf-8"))["baseUrl"]


def request(method, path, payload=None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request_value = urllib.request.Request(
        read_endpoint() + path,
        data=body,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request_value, timeout=15) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise SystemExit("ALFWorld bridge error {}: {}".format(error.code, detail))


def main():
    parser = argparse.ArgumentParser(description="Interact with the current ALFWorld episode")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("state")
    step = subparsers.add_parser("step")
    step.add_argument("action")
    args = parser.parse_args()
    if args.command == "state":
        result = request("GET", "/state")
    else:
        result = request("POST", "/step", {"command": args.action})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
