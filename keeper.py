"""Read and restore the models serving on a local Unsloth Studio instance."""

import fcntl
import getpass
import http.client
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.parse import urlencode


STATUS = "/api/inference/status"
MULTI_MODEL = "/api/settings/multi-model"
REQUESTED_SETTINGS = {
    "requested_context_length": "max_seq_length",
    "requested_gpu_ids": "gpu_ids",
    "requested_parallel_slots": "n_parallel",
    "requested_n_batch": "n_batch",
    "requested_n_ubatch": "n_ubatch",
    "requested_load_mode": "load_mode",
    "requested_spec_draft_cache_type": "spec_draft_cache_type",
    "requested_ctx_checkpoints": "ctx_checkpoints",
    "requested_cache_ram": "cache_ram",
    "requested_llama_extra_args": "llama_extra_args",
    "requested_reasoning_budget": "reasoning_budget",
    "requested_reasoning_budget_message": "reasoning_budget_message",
    "vision_disabled_by_user": "disable_vision",
    "mlx_kv_quant_requested": "mlx_kv_quant",
    "mlx_kv_bits_requested": "mlx_kv_bits",
    "mlx_int8_prefill_requested": "mlx_int8_prefill",
    "mlx_ane_prefill_requested": "mlx_ane_prefill",
    "mlx_fast_verify_requested": "mlx_fast_verify",
}
RUNTIME_SETTINGS = (
    "engine", "engine_parallelism", "engine_precision", "engine_kv_cache_dtype",
    "engine_seed", "engine_gpu_memory_utilization", "load_in_4bit", "mlx_preserve_dtype",
    "chat_template_override", "cache_type_kv", "npu_power_mode", "npu_prefill_chunk_len",
    "npu_img_pre_resize", "speculative_type", "spec_draft_n_max", "spec_draft_model",
    "tensor_parallel", "engram_precision", "gpu_memory_mode", "gpu_layers", "n_cpu_moe",
    "tensor_split",
)
LOAD_SETTINGS = frozenset(REQUESTED_SETTINGS.values()) | frozenset(RUNTIME_SETTINGS)


class KeeperError(Exception):
    pass


class APIError(KeeperError):
    def __init__(self, status, detail):
        self.status = status
        super().__init__(f"Studio HTTP {status}: {detail}")


class Studio:
    def __init__(self, port, key=""):
        self.port = port
        self.key = key

    def request(self, method, route, payload=None, timeout=6):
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

    def wait_ready(self, root_id=None, wait=45):
        deadline = time.monotonic() + wait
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
                raise KeeperError(f"Studio is not healthy at http://127.0.0.1:{self.port}.")
            time.sleep(1)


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


def valid_key(key):
    return isinstance(key, str) and bool(key) and all(33 <= ord(character) <= 126 for character in key)


def read_key(path):
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError) as error:
        raise KeeperError("No valid saved API key; run load-models-at-boot enable.") from error
    key = profile.get("key") if isinstance(profile, dict) else None
    if not valid_key(key):
        raise KeeperError("No valid saved API key; run load-models-at-boot enable.")
    return key


def verify_key(port, root_id, profile):
    Studio(port).wait_ready(root_id)
    try:
        saved = read_key(profile)
    except KeeperError:
        saved = None
    key = saved
    while True:
        if not key:
            print("Use a full-access key from this Studio instance's Settings → API.")
            key = getpass.getpass("Local Studio API key (blank cancels): ").strip()
            if not key:
                return None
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
        if key != saved:
            profile.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            atomic_write(profile, json.dumps({"key": key}) + "\n", mode=0o600)
        return studio


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def model_identity(checkpoint, quant):
    if quant and checkpoint.casefold().endswith(f":{quant.casefold()}"):
        checkpoint = checkpoint[: -len(quant) - 1]
    return checkpoint, quant


def model_label(identity):
    checkpoint, quant = identity
    return f"{checkpoint}:{quant}" if quant else checkpoint


def serving_models(status):
    checkpoints = status.get("serving_checkpoints")
    quants = status.get("serving_quants")
    if not isinstance(checkpoints, list) or not isinstance(quants, list) or len(checkpoints) != len(quants):
        raise KeeperError("Studio did not report a complete list of serving models.")
    for checkpoint, quant in zip(checkpoints, quants):
        if not isinstance(checkpoint, str) or not checkpoint or (quant is not None and not isinstance(quant, str)):
            raise KeeperError("Studio did not report a usable model checkpoint or quant.")
    return [model_identity(checkpoint, quant) for checkpoint, quant in zip(checkpoints, quants)]


def loading(status):
    return bool(status.get("load_in_flight") or status.get("loading"))


def snapshot_models(studio, path, allow_empty=False):
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with path.with_name("snapshot.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another snapshot or restore is running; kept the previous snapshot.")
            return False
        initial = studio.request("GET", STATUS)
        if loading(initial):
            print("Studio is changing models; kept the previous snapshot.")
            return False
        serving = serving_models(initial)
        if not serving and not allow_empty:
            print("Studio has no serving models; kept the previous snapshot.")
            return False
        if any(checkpoint.startswith("ref:") for checkpoint, _ in serving):
            print("Studio gave a process-only reference for a local model; kept the previous snapshot.")
            return False
        models = []
        for identity in serving:
            route = STATUS + "?" + urlencode({"model": model_label(identity)})
            status = studio.request("GET", route)
            checkpoint = status.get("model_identifier")
            if loading(status) or not checkpoint or model_identity(checkpoint, status.get("gguf_variant")) != identity:
                print("Studio's models changed or could not be identified; kept the previous snapshot.")
                return False
            settings = {key: status[key] for key in RUNTIME_SETTINGS if status.get(key) is not None}
            settings.update(
                (target, status[source]) for source, target in REQUESTED_SETTINGS.items()
                if status.get(source) is not None
            )
            models.append({"model_path": identity[0], "gguf_variant": identity[1], "settings": settings})
        final = studio.request("GET", STATUS)
        if loading(final) or serving_models(final) != serving:
            print("Studio changed models during the snapshot; kept the previous snapshot.")
            return False
        snapshot = {"version": 1, "boot_id": boot_id(), "models": models}
        atomic_write(path, json.dumps(snapshot, indent=2) + "\n", mode=0o600)
        print("Saved serving models:", ", ".join(map(model_label, serving)) or "(none)")
        return True


def restore_models(studio, path):
    if not path.is_file():
        print("No model snapshot to restore.")
        return
    with path.with_name("snapshot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        if snapshot.get("version") != 1:
            raise KeeperError("Unknown model snapshot format.")
        current_boot = boot_id()
        marker = path.with_name("restore-boot-id")
        if snapshot["boot_id"] == current_boot or (marker.is_file() and marker.read_text().strip() == current_boot):
            print("Nothing to restore: this boot has already been snapshotted or restored.")
            return
        models = snapshot["models"]
        status = studio.request("GET", STATUS)
        if loading(status) or serving_models(status):
            atomic_write(marker, current_boot + "\n", mode=0o600)
            print("Studio is already serving or loading models; skipped boot restore.")
            return
        if len(models) > 1 and status.get("multi_model_mode") == "off":
            raise KeeperError("Studio multi-model mode is off; cannot restore several models without replacing one.")
        atomic_write(marker, current_boot + "\n", mode=0o600)
        failures = []
        for model in models:
            identity = (model["model_path"], model["gguf_variant"])
            label = model_label(identity)
            if loading(studio.request("GET", STATUS)):
                raise KeeperError("A different load started during boot restore; stopped restoring.")
            settings = {key: value for key, value in model["settings"].items() if key in LOAD_SETTINGS}
            payload = {**settings, "model_path": identity[0], "use_saved_settings": True, "alongside": True}
            if identity[1]:
                payload["gguf_variant"] = identity[1]
            print(f"Restoring {label}…", flush=True)
            try:
                studio.request("POST", "/api/inference/load", payload, timeout=600)
            except KeeperError as error:
                failures.append(label)
                print(f"Could not restore {label}: {error}", flush=True)
        resident = serving_models(studio.request("GET", STATUS))
        missing = [
            model_label((model["model_path"], model["gguf_variant"])) for model in models
            if (model["model_path"], model["gguf_variant"]) not in resident
        ]
        if missing or failures:
            raise KeeperError("Boot restore incomplete: " + ", ".join(dict.fromkeys(missing + failures)))
        print("Boot restore verified:", ", ".join(map(model_label, resident)) or "(none)")
