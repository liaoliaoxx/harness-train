#!/usr/bin/env python3

import argparse
import hmac
import json
import os
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def install_textworld_compatibility_stubs():
    readline = types.ModuleType("readline")
    sys.modules["readline"] = readline

    jericho = types.ModuleType("jericho")

    class FrotzEnv:
        pass

    class UnsupportedGameWarning(Warning):
        pass

    class TruncatedInputActionWarning(Warning):
        pass

    jericho.FrotzEnv = FrotzEnv
    jericho.UnsupportedGameWarning = UnsupportedGameWarning
    jericho.TruncatedInputActionWarning = TruncatedInputActionWarning
    sys.modules["jericho"] = jericho


install_textworld_compatibility_stubs()

import textworld  # noqa: E402
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler  # noqa: E402


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def normalize_command(command):
    return " ".join(str(command or "").strip().lower().split())


def task_description(observation):
    marker = "Your task is to:"
    if marker not in observation:
        return None
    return observation.split(marker, 1)[1].strip().splitlines()[0].strip()


def command_action(command):
    normalized = normalize_command(command)
    verb = normalized.split(" ", 1)[0] if normalized else ""
    mapping = {
        "go": "NAVIGATE",
        "take": "PICKUP",
        "put": "PUT",
        "move": "PUT",
        "open": "OPEN",
        "close": "CLOSE",
        "use": "TOGGLE",
        "toggle": "TOGGLE",
        "heat": "HEAT",
        "cool": "COOL",
        "clean": "CLEAN",
        "slice": "SLICE",
        "look": "VERIFY_STATE",
        "inventory": "VERIFY_STATE",
    }
    return mapping.get(verb, "OTHER")


class AlfworldEpisode:
    def __init__(self, game_path, max_steps=50):
        self.game_path = Path(game_path).resolve()
        if not self.game_path.is_file() or self.game_path.name != "game.tw-pddl":
            raise ValueError("invalid ALFWorld TextWorld game: {}".format(self.game_path))
        self.max_steps = int(max_steps)
        self.environment = None
        self.state = None
        self.done = False
        self.steps = 0
        self.events = []
        self.lock = threading.Lock()
        self._open()

    def _open(self):
        request_infos = textworld.EnvInfos(
            won=True,
            score=True,
            max_score=True,
            admissible_commands=True,
            policy_commands=False,
            intermediate_reward=True,
            extras=["gamefile"],
        )
        self.environment = textworld.start(
            str(self.game_path),
            request_infos=request_infos,
            wrappers=[AlfredDemangler()],
        )
        self.reset()

    def _state_payload(self, reward=0, include_policy=False):
        state = self.state
        admissible = list(state.get("admissible_commands") or [])
        policy = list(state.get("policy_commands") or [])
        observation = str(state.get("feedback") or state.get("raw") or "")
        payload = {
            "gamePath": self.game_path.relative_to(PROJECT_ROOT).as_posix(),
            "observation": observation,
            "objective": state.get("objective") or task_description(observation),
            "admissibleCommands": admissible,
            "reward": float(reward or 0),
            "score": float(state.get("score") or 0),
            "maxScore": float(state.get("max_score") or 1),
            "won": bool(state.get("won")),
            "done": bool(self.done),
            "steps": self.steps,
        }
        if include_policy:
            payload["policyCommands"] = policy
        return payload

    def reset(self, include_policy=False):
        with self.lock:
            self.state = self.environment.reset()
            self.done = False
            self.steps = 0
            self.events = []
            payload = self._state_payload(include_policy=include_policy)
            self.events.append({"type": "reset", "state": self._state_payload()})
            return payload

    def step(self, command):
        with self.lock:
            if self.done:
                raise RuntimeError("episode is already complete; reset before stepping again")
            normalized = normalize_command(command)
            if not normalized:
                raise ValueError("command must not be empty")
            admissible_before = set(self.state.get("admissible_commands") or [])
            valid = normalized in admissible_before
            self.state, reward, environment_done = self.environment.step(normalized)
            self.steps += 1
            self.done = bool(environment_done or self.steps >= self.max_steps)
            payload = self._state_payload(reward)
            payload.update({
                "command": normalized,
                "validAction": valid,
                "semanticAction": command_action(normalized),
                "truncated": self.steps >= self.max_steps and not bool(environment_done),
            })
            self.events.append({"type": "step", **payload})
            return payload

    def summary(self, include_policy=False):
        commands = [event for event in self.events if event["type"] == "step"]
        state_changes = [
            event for event in commands
            if event["semanticAction"] not in ("VERIFY_STATE", "OTHER", "NAVIGATE")
        ]
        verified = any(
            event["semanticAction"] == "VERIFY_STATE"
            for event in commands[1:]
        )
        invalid = sum(not event["validAction"] for event in commands)
        return {
            "gamePath": self.game_path.relative_to(PROJECT_ROOT).as_posix(),
            "success": bool(self.state.get("won")),
            "score": float(self.state.get("score") or 0),
            "maxScore": float(self.state.get("max_score") or 1),
            "environmentSteps": len(commands),
            "stateChangingSteps": len(state_changes),
            "invalidActionCount": invalid,
            "explicitVerification": verified,
            "events": self.events if include_policy else self.public_events(),
        }

    def public_events(self):
        events = []
        for event in self.events:
            item = json.loads(json.dumps(event))
            if item.get("type") == "reset":
                item.get("state", {}).pop("policyCommands", None)
            else:
                item.pop("policyCommands", None)
            events.append(item)
        return events

    def close(self):
        if self.environment is not None:
            self.environment.close()
            self.environment = None


def run_oracle_episode(game_path, max_steps=50, verify_reset=True):
    episode = AlfworldEpisode(game_path, max_steps=max_steps)
    try:
        first_reset = episode._state_payload(include_policy=True)
        if verify_reset:
            second_reset = episode.reset(include_policy=True)
            reset_stable = (
                first_reset["observation"] == second_reset["observation"]
                and first_reset["admissibleCommands"] == second_reset["admissibleCommands"]
                and first_reset["policyCommands"] == second_reset["policyCommands"]
            )
        else:
            reset_stable = None

        while not episode.done:
            policy = list(episode.state.get("policy_commands") or [])
            if not policy:
                break
            episode.step(policy[0])
        result = episode.summary()
        result["resetStable"] = reset_stable
        result["oraclePlanExhausted"] = not bool(episode.state.get("policy_commands") or [])
        return result
    finally:
        episode.close()


class BridgeHandler(BaseHTTPRequestHandler):
    server_version = "ALFWorldBridge/1"

    def log_message(self, format_string, *args):
        return

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _write_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized_evaluator(self):
        expected = self.server.evaluator_token
        supplied = self.headers.get("X-ALFWorld-Evaluator-Token", "")
        return bool(expected) and hmac.compare_digest(supplied, expected)

    def do_GET(self):
        if self.path == "/health":
            self._write_json(200, {"ok": True})
        elif self.path == "/state":
            self._write_json(200, self.server.episode._state_payload())
        elif self.path == "/summary":
            self._write_json(200, self.server.episode.summary())
        elif self.path == "/evaluator/summary":
            if not self._authorized_evaluator():
                self._write_json(403, {"error": "forbidden"})
                return
            self._write_json(200, self.server.episode.summary(include_policy=True))
        else:
            self._write_json(404, {"error": "unknown endpoint"})

    def do_POST(self):
        try:
            if self.path == "/reset":
                payload = self.server.episode.reset()
            elif self.path == "/step":
                payload = self.server.episode.step(self._read_json().get("command"))
            elif self.path == "/shutdown":
                payload = {"ok": True}
                def shutdown_after_response():
                    time.sleep(0.05)
                    self.server.shutdown()

                threading.Thread(target=shutdown_after_response, daemon=True).start()
            else:
                self._write_json(404, {"error": "unknown endpoint"})
                return
        except Exception as error:
            try:
                self._write_json(400, {"error": type(error).__name__, "message": str(error)})
            except Exception:
                pass
            return
        try:
            self._write_json(200, payload)
        except Exception:
            pass


def serve(args):
    episode = AlfworldEpisode(args.game, max_steps=args.max_steps)
    server = ThreadingHTTPServer((args.host, args.port), BridgeHandler)
    server.episode = episode
    server.evaluator_token = args.evaluator_token or os.environ.get("ALFWORLD_EVALUATOR_TOKEN")
    ready = {"host": args.host, "port": server.server_address[1], "game": str(Path(args.game).resolve())}
    if args.ready_file:
        write_json(args.ready_file, ready)
    print(json.dumps(ready), flush=True)
    try:
        server.serve_forever()
    finally:
        episode.close()
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description="ALFWorld TextWorld episode bridge")
    subparsers = parser.add_subparsers(dest="command", required=True)

    oracle = subparsers.add_parser("oracle-smoke")
    oracle.add_argument("--game", required=True)
    oracle.add_argument("--max-steps", type=int, default=50)
    oracle.add_argument("--output")

    server = subparsers.add_parser("serve")
    server.add_argument("--game", required=True)
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=0)
    server.add_argument("--max-steps", type=int, default=50)
    server.add_argument("--ready-file")
    server.add_argument("--evaluator-token")

    args = parser.parse_args()
    if args.command == "serve":
        serve(args)
        return

    result = run_oracle_episode(args.game, max_steps=args.max_steps)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False))
    if not result["success"] or not result["resetStable"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
