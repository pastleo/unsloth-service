"""Configure and maintain a set of resident models in local Unsloth Studio."""

from dataclasses import dataclass
import fcntl
import getpass
import http.client
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time


MULTI_MODEL = "/api/settings/multi-model"
HUB_REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


class KeeperError(Exception):
    pass


class APIError(KeeperError):
    def __init__(self, status, detail):
        self.status = status
        super().__init__(f"Studio HTTP {status}: {detail}")


@dataclass(frozen=True)
class ModelChoice:
    loaded: bool
    quant: str | None = None


def model_choices(rows):
    # Studio lists explicit pins for multi-quant repos, but may only return
    # the bare id plus `quant` for a repo with one cached quant.
    explicit = {}
    gguf_repos = set()
    for row in rows:
        model_id = row["id"]
        repo, _, suffix = model_id.partition(":")
        quant = row.get("quant")
        if HUB_REPO.fullmatch(repo) and isinstance(quant, str) and quant:
            gguf_repos.add(repo.casefold())
            if suffix.casefold() == quant.casefold():
                explicit[model_id.casefold()] = (model_id, ModelChoice(row["loaded"], quant))

    choices = {}
    for row in rows:
        model_id = row["id"]
        repo, _, suffix = model_id.partition(":")
        target = row.get("alias_for")
        if isinstance(target, str):
            # The alias rewrite applies to inference requests, not to /load.
            repo = target.partition(":")[0]
        if HUB_REPO.fullmatch(repo) and (
            repo.casefold() in gguf_repos or "gguf" in repo.split("/")[1].casefold()
        ):
            quant = row.get("quant")
            if target or suffix or not isinstance(quant, str) or not quant:
                continue
            pinned = f"{repo}:{quant}"
            if pinned.casefold() not in explicit:
                choices[pinned] = ModelChoice(row["loaded"], quant)
        else:
            choices[model_id] = ModelChoice(row["loaded"])
    choices.update(explicit.values())
    return choices


class Studio:
    def __init__(self, port, key=""):
        self.port = port
        self.key = key

    def request(self, method, route, payload=None, timeout=15):
        headers = {"Accept": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        if payload is not None:
            headers["Content-Type"] = "application/json"
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            connection.request(
                method, route, json.dumps(payload) if payload is not None else None, headers
            )
            response = connection.getresponse()
            raw = response.read()
        except (OSError, http.client.HTTPException) as error:
            raise KeeperError(f"Couldn't reach Studio at 127.0.0.1:{self.port}: {error}") from error
        finally:
            connection.close()
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeError):
            data = None
        if not 200 <= response.status < 300:
            detail = str(data.get("detail", response.reason)) if isinstance(data, dict) else response.reason
            if self.key:
                detail = detail.replace(self.key, "[redacted]")
            raise APIError(response.status, " ".join(detail.split())[:500])
        if not isinstance(data, dict):
            raise KeeperError(f"Studio returned an unexpected response for {route}.")
        return data

    def wait_ready(self, root_id=None):
        deadline = time.monotonic() + 45
        while True:
            try:
                report = self.request("GET", "/api/health", timeout=3)
            except KeeperError:
                report = {}
            if report.get("status") == "healthy" and report.get("service") == "Unsloth UI Backend":
                if root_id and report.get("studio_root_id") != root_id:
                    raise KeeperError(f"A different Studio instance is listening on port {self.port}.")
                return report
            if time.monotonic() >= deadline:
                raise KeeperError(f"Studio did not become healthy at http://127.0.0.1:{self.port}.")
            time.sleep(1)

    def catalog(self):
        rows = self.request("GET", "/v1/models").get("data")
        if not isinstance(rows, list) or any(
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or not isinstance(row.get("loaded"), bool)
            for row in rows
        ):
            raise KeeperError("Studio's model catalog does not report model residency.")
        return model_choices(rows)


def atomic_write(path, text, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as fp:
        temporary = Path(fp.name)
        try:
            fp.write(text)
            fp.flush()
            os.fchmod(fp.fileno(), mode)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_profile(path):
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as error:
        raise KeeperError("The saved profile is invalid; run unsloth-service models again.") from error
    if (
        not isinstance(profile, dict)
        or not valid_key(profile.get("key"))
        or not isinstance(profile.get("models"), list)
        or any(not isinstance(model, str) or not model for model in profile["models"])
    ):
        raise KeeperError("The saved profile is invalid; run unsloth-service models again.")
    return profile


def valid_key(key):
    return isinstance(key, str) and bool(key) and all(33 <= ord(character) <= 126 for character in key)


def write_profile(profile, key, models):
    atomic_write(profile, json.dumps({"key": key, "models": models}) + "\n", mode=0o600)


def save_verified_key(profile, key):
    profile.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with profile.with_name("lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            current = read_profile(profile)
        except (FileNotFoundError, KeeperError):
            current = {"models": []}
        if current.get("key") != key:
            write_profile(profile, key, current["models"])
        return current["models"]


def select_models(catalog, previous):
    if not catalog:
        raise KeeperError("Studio lists no models. Add or download one in Studio first.")
    choices = sorted(catalog, key=str.casefold)
    for index, model in enumerate(choices, start=1):
        print(f"{index:3}. {model}{' [loaded]' if catalog[model].loaded else ''}")
    if previous:
        print("Saved selection:", ", ".join(previous))
        if not all(model in catalog for model in previous):
            print("Some saved IDs are unavailable or unpinned. Choose their exact IDs from the list.")
            previous = []
    while True:
        prompt = "Model numbers, separated by spaces or commas (q cancels"
        prompt += "; Enter keeps saved selection): " if previous else "): "
        answer = input(prompt).strip()
        if answer.casefold() == "q":
            return []
        if not answer and previous:
            return previous
        try:
            numbers = [int(value) for value in answer.replace(",", " ").split()]
            if numbers and all(1 <= number <= len(choices) for number in numbers):
                return list(dict.fromkeys(choices[number - 1] for number in numbers))
        except ValueError:
            pass
        print("Choose one or more of the displayed numbers.")


def ensure_models(studio, models, interactive=False):
    catalog = studio.catalog()
    unavailable = [model for model in models if model not in catalog]
    if unavailable:
        raise KeeperError("Model IDs are unavailable or unpinned; rerun unsloth-service models: " + ", ".join(unavailable))
    missing = [model for model in models if not catalog[model].loaded]
    if len(models) > 1 and missing and not studio.request("GET", MULTI_MODEL).get("enabled"):
        if not interactive or input("Enable Studio's multi-model mode (When they fit)? [y/N] ").lower().strip() not in {"y", "yes"}:
            raise KeeperError("Enable multi-model mode in Studio to keep multiple models loaded.")
        studio.request("PUT", MULTI_MODEL, {"mode": "fit"})
    for model in missing:
        print(f"Loading {model}…", flush=True)
        payload = {"model_path": model, "use_saved_settings": True, "alongside": True}
        if catalog[model].quant:
            payload["gguf_variant"] = catalog[model].quant
        try:
            studio.request("POST", "/api/inference/load", payload, timeout=600)
        except APIError as error:
            if error.status in {401, 403}:
                raise
            print(f"{model}: {error}", file=sys.stderr, flush=True)
    confirmed = studio.catalog() if missing else catalog
    failed = [model for model in models if model not in confirmed or not confirmed[model].loaded]
    if failed:
        raise KeeperError("Still unloaded after checking Studio: " + ", ".join(failed))
    print("Confirmed loaded: " + ", ".join(models), flush=True)


def configure(port, profile, root_id=None):
    Studio(port).wait_ready(root_id)
    previous = {}
    if profile.exists():
        try:
            previous = read_profile(profile)
        except KeeperError as error:
            print(error, file=sys.stderr)
    key = previous.get("key")
    while True:
        if not key:
            print("Use a full-access key from Unsloth Studio → Settings → API.")
            key = getpass.getpass("Local Studio API key (blank cancels): ").strip()
            if not key:
                return False
        if not valid_key(key):
            print("Invalid API key format.")
            key = None
            continue
        studio = Studio(port, key)
        try:
            studio.request("GET", MULTI_MODEL)
        except APIError as error:
            if error.status not in {401, 403}:
                raise
            print("Studio rejected that key. A full-access key is required.")
            key = None
            continue
        break
    saved_models = save_verified_key(profile, key)
    models = select_models(studio.catalog(), saved_models)
    if not models:
        return False
    with profile.with_name("lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if read_profile(profile)["key"] != key:
            raise KeeperError("The saved API key changed during setup; rerun unsloth-service models.")
        ensure_models(studio, models, interactive=True)
        write_profile(profile, key, models)
    return True


def reconcile(port, profile_path, root_id=None):
    credentials = os.environ.get("CREDENTIALS_DIRECTORY")
    with profile_path.with_name("lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Interactive model configuration is in progress; skipping this check.")
            return
        profile = read_profile(Path(credentials) / "profile.json" if credentials else profile_path)
        if not profile["models"]:
            print("No models configured yet.")
            return
        studio = Studio(port, profile["key"])
        studio.wait_ready(root_id)
        ensure_models(studio, profile["models"])
