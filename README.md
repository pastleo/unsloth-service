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
If the old standalone Model Keeper units exist, it reuses their timer and
profile and directs subsequent timer runs to this CLI. It does not restart
Studio or the timer.

```sh
unsloth-service list
unsloth-service models           # choose instance, then models
unsloth-service models nvidia    # skip the instance picker
unsloth-service logs amd -f      # follow model checks
unsloth-service logs nvidia --studio -b
unsloth-service uninstall nvidia
```

In `models`, use a separate full-access API key for that instance. The key is
saved privately as soon as Studio verifies it. The app waits for all selected
models (including exact GGUF quants) to be resident before enabling the timer.
The timer runs at user-manager startup and every ten minutes. An inference-only
key can still be used for remote clients.

Uninstall stops and removes a managed instance's user units and keeps its
runtime, Studio data, and model selection. For an adopted instance it detaches
management and restores the old keeper command if applicable; it does not
stop the original Studio service.
