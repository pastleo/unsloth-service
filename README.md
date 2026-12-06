# Unsloth Service

Run named Unsloth Studio instances on separate GPUs with systemd user services.
Each managed instance has its own port, Studio state and authentication,
PyTorch environment, and llama.cpp backend. Model downloads share the user's
Hugging Face Hub cache. The source checkout can live anywhere; no Homebrew
or root install is required.

On Linux with systemd, Git, and `/usr/bin/python3`, run from this checkout:

```sh
./unsloth-service install amd --gpu amd:0 --port 8888
./unsloth-service install nvidia --gpu nvidia:0 --port 8889
```

The installer downloads the official Studio installer and verifies that the
new instance's PyTorch and llama.cpp each see just its chosen GPU. NVIDIA
indices are stored as UUIDs. Keep the checkout in place: the first install
links `~/.local/bin/unsloth-service` to it. Add `~/.local/bin` to your `PATH`
if needed. The services bind to localhost. If your user manager does not
start before login, enable lingering with `loginctl enable-linger "$USER"`.

To manage an existing `unsloth-studio.service` without interrupting it:

```sh
./unsloth-service adopt amd --gpu amd:0 --port 8888
```

`adopt` records the existing GPU and port rather than reconfiguring Studio.
It does not restart Studio. If the old standalone Model Keeper exists,
the new workflow can reuse its saved API key.

```sh
unsloth-service list
unsloth-service load-models-at-boot enable      # choose an instance
unsloth-service load-models-at-boot enable amd  # choose it by name
unsloth-service load-models-at-boot save-now amd
unsloth-service load-models-at-boot disable amd
unsloth-service load-models-at-boot logs amd -f # follow snapshots and restores
unsloth-service logs nvidia -b                  # Studio service logs
unsloth-service uninstall nvidia
```

Use a full-access Studio API key for the chosen instance. The key is saved
privately as soon as Studio verifies it. Enabling takes an initial snapshot
and removes the old periodic reload timer, if present.

Every ten minutes the watcher reads Studio's serving model list. The restore
service also takes a final snapshot before Studio stops during a clean shutdown.
These snapshots do not load or unload models. A failed check, a model switch
in progress, an empty list, or a process-only local checkpoint reference leaves
the last usable snapshot in place. To intentionally remember no models, run
`unsloth-service load-models-at-boot save-now amd --allow-empty` while Studio
has no serving models.

On the next boot, the one-shot service loads the last snapshot once, then checks
which models are serving. It uses exact GGUF quants and the launch settings the
API reported, with Studio's saved model settings filling in missing values.
Browser-only presets and per-request generation settings are not captured.
The restore skips an instance that's already serving or loading models.

Uninstall stops and removes a managed instance's user units and keeps its
runtime, Studio data, and snapshot. For an adopted instance it detaches
management without stopping the original Studio service.
