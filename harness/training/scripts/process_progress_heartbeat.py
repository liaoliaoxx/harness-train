#!/usr/bin/env python3

import argparse
import datetime
import time
from pathlib import Path


def process_tree(root_pid):
    pending = [root_pid]
    seen = set()
    while pending:
        pid = pending.pop()
        if pid in seen or not Path("/proc/{}".format(pid)).exists():
            continue
        seen.add(pid)
        children_path = Path("/proc/{}/task/{}/children".format(pid, pid))
        try:
            pending.extend(int(value) for value in children_path.read_text().split())
        except (OSError, ValueError):
            pass
    return seen


def progress_files(pids):
    paths = set()
    for pid in pids:
        fd_root = Path("/proc/{}/fd".format(pid))
        try:
            descriptors = list(fd_root.iterdir())
        except OSError:
            continue
        for descriptor in descriptors:
            try:
                target = descriptor.resolve(strict=True)
            except OSError:
                continue
            if target.name in {"events.jsonl", "stderr.log"}:
                paths.add(target)
    return paths


def newest_progress(pids):
    records = []
    for path in progress_files(pids):
        try:
            stat = path.stat()
        except OSError:
            continue
        records.append((stat.st_mtime, stat.st_size, path))
    return max(records, default=None)


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")


def main():
    parser = argparse.ArgumentParser(description="Mirror descendant artifact activity into a pipeline log")
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--interval-seconds", type=int, default=60)
    args = parser.parse_args()

    args.log.parent.mkdir(parents=True, exist_ok=True)
    while Path("/proc/{}".format(args.pid)).exists():
        pids = process_tree(args.pid)
        progress = newest_progress(pids)
        if progress is None:
            detail = "progress=none"
        else:
            modified, size, path = progress
            age = max(0, int(time.time() - modified))
            detail = "progress_age_seconds={} progress_size={} progress_path={}".format(
                age, size, path
            )
        with args.log.open("a", encoding="utf-8") as handle:
            handle.write("HEARTBEAT_AT={} root_pid={} descendants={} {}\n".format(
                timestamp(), args.pid, len(pids) - 1, detail
            ))
            handle.flush()
        time.sleep(max(5, args.interval_seconds))

    with args.log.open("a", encoding="utf-8") as handle:
        handle.write("HEARTBEAT_STOPPED_AT={} root_pid={}\n".format(timestamp(), args.pid))


if __name__ == "__main__":
    main()
