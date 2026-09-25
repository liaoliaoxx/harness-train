import datetime
import hashlib
import json
import os
import socket
import traceback
from pathlib import Path


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def process_start_ticks(pid):
    try:
        fields = Path("/proc/{}/stat".format(pid)).read_text(encoding="utf-8").split()
        return fields[21]
    except Exception:
        return None


def process_matches(pid, start_ticks):
    return process_start_ticks(pid) == str(start_ticks)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def reconcile_stale_launches(output_root):
    launch_root = Path(output_root) / "manifests" / "launches"
    stale = []
    if not launch_root.exists():
        return stale
    for path in launch_root.glob("*/launch.json"):
        launch = json.loads(path.read_text(encoding="utf-8"))
        if launch.get("status") != "running":
            continue
        if process_matches(launch.get("pid"), launch.get("processStartTicks")):
            continue
        launch["status"] = "failed"
        launch["failure"] = {
            "type": "stale_process",
            "message": "recorded process is no longer running",
        }
        launch["finishedAt"] = utc_now()
        write_json(path, launch)
        stale.append(launch["launchId"])
    manifest_path = Path(output_root) / "manifests" / "experiment.json"
    if stale and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("activeLaunch") in stale:
            manifest.pop("activeLaunch", None)
            manifest["status"] = "failed"
            manifest["failure"] = {
                "type": "stale_process",
                "message": "active launch process exited without finalizing its manifest",
            }
            manifest["failedAt"] = utc_now()
            write_json(manifest_path, manifest)
    return stale


class LaunchRecorder:
    def __init__(self, experiment, command, argv):
        self.experiment = experiment
        self.command = command
        self.argv = list(argv)
        self.launch_id = "{}-pid{}".format(
            datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"),
            os.getpid(),
        )
        self.root = experiment.output_root / "manifests" / "launches" / self.launch_id
        self.path = self.root / "launch.json"

    def start(self):
        self.root.mkdir(parents=True, exist_ok=False)
        frozen_config = self.root / "experiment-config.json"
        frozen_config.write_bytes(self.experiment.config_path.read_bytes())
        effective_config = json.loads(json.dumps(self.experiment.config))
        effective_config["training"] = self.experiment.training
        effective_config_path = self.root / "effective-config.json"
        write_json(effective_config_path, effective_config)
        launch = {
            "schemaVersion": 1,
            "launchId": self.launch_id,
            "experimentId": self.experiment.config["experimentId"],
            "command": self.command,
            "argv": self.argv,
            "status": "running",
            "startedAt": utc_now(),
            "pid": os.getpid(),
            "processStartTicks": process_start_ticks(os.getpid()),
            "hostname": socket.gethostname(),
            "cwd": os.getcwd(),
            "configPath": str(self.experiment.config_path),
            "frozenConfig": str(frozen_config.relative_to(self.experiment.output_root)),
            "frozenConfigSha256": sha256_file(frozen_config),
            "effectiveConfig": str(effective_config_path.relative_to(self.experiment.output_root)),
            "effectiveConfigSha256": sha256_file(effective_config_path),
            "effectiveTraining": self.experiment.training,
        }
        write_json(self.path, launch)
        manifest_path = self.experiment.output_root / "manifests" / "experiment.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["status"] = "running"
        manifest["phase"] = self.command
        manifest["activeLaunch"] = self.launch_id
        manifest["effectiveTraining"] = self.experiment.training
        manifest.pop("failure", None)
        manifest.pop("failedAt", None)
        write_json(manifest_path, manifest)

    def finish(self, error=None):
        launch = json.loads(self.path.read_text(encoding="utf-8"))
        launch["finishedAt"] = utc_now()
        if error is None:
            launch["status"] = "completed"
        else:
            launch["status"] = "failed"
            launch["failure"] = {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": "".join(traceback.format_exception(type(error), error, error.__traceback__))[-20000:],
            }
        write_json(self.path, launch)

        manifest_path = self.experiment.output_root / "manifests" / "experiment.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.pop("activeLaunch", None)
        manifest["lastLaunch"] = self.launch_id
        if error is not None:
            manifest["status"] = "failed"
            manifest["failure"] = launch["failure"]
            manifest["failedAt"] = launch["finishedAt"]
        elif manifest.get("status") == "running":
            manifest["status"] = "partial_complete"
            manifest["completedPhase"] = self.command
            manifest.pop("failure", None)
            manifest.pop("failedAt", None)
        write_json(manifest_path, manifest)
