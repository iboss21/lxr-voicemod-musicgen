# Model Hosting & Startup Prefetch

How model weights get from Hugging Face onto the machine running this
engine, and how to point the engine at a private mirror instead of the
upstream public repos.

## The short version

Weights are **not** stored in git — they're multi-gigabyte files that live
on Hugging Face and get pulled onto the host at deploy time. `checkpoints/`
is gitignored and stays that way.

```bash
# One-time, at deploy: pull weights before serving traffic
ACESTEP_MODEL_REPO_OVERRIDES=configs/model_repos/laki-muz.json \
HF_TOKEN=hf_xxxxxxxx \
./prefetch_models.sh

# Then start the server with eager loading so the first request is fast
ACESTEP_NO_INIT=false ./start_api_server.sh
```

## Why prefetch

By default the server lazy-loads weights on the first generation request
(`ACESTEP_NO_INIT` defaults to `true`). That's convenient for local
development, but in production it means the first customer to press
Generate waits out a multi-gigabyte download. `prefetch_models.sh` pulls
them ahead of time so the server comes up warm.

## Pointing at a private mirror

The registries in this repo default to the upstream public Hugging Face
repos. A deployment can redirect any or all of them without editing source
— which matters, because editing the registries in place would mean
re-resolving a merge conflict on every upstream sync.

Set `ACESTEP_MODEL_REPO_OVERRIDES` to either inline JSON or a path to a
JSON file mapping model name → repo id:

```bash
# Inline
export ACESTEP_MODEL_REPO_OVERRIDES='{"acestep-v15-xl-turbo": "myorg/my-turbo"}'

# Or a file — one is shipped for the Like A King Inc mirror
export ACESTEP_MODEL_REPO_OVERRIDES=configs/model_repos/laki-muz.json
```

Any model **not** listed falls back to its upstream default, so a partial
mirror is fine — list only what you actually host.

A malformed override, a missing file, or a non-object JSON payload logs a
warning and falls back to upstream rather than crashing the server.

### Private repos need a token

If the mirror is private (as `iBossonline/laki-muz*` currently is),
anonymous download will fail with a 401/404. Set a Hugging Face token with
read access on the host:

```bash
export HF_TOKEN=hf_xxxxxxxx
```

Treat this like any other secret: inject it via the host's secret manager
or environment, never commit it.

## Bundle vs. standalone repos

Two different layouts exist, and the distinction matters:

- **Bundle** — one repo containing several components in subdirectories
  (`vae/`, `Qwen3-Embedding-0.6B/`, `acestep-5Hz-lm-1.7B/`,
  `acestep-v15-turbo/`). Upstream this is `ACE-Step/Ace-Step1.5`. Its
  snapshot is downloaded to the checkpoints **root** so each component
  lands in its own subdirectory.
- **Standalone** — one repo per model variant (the XL models, alternative
  LM sizes). Downloaded into `checkpoints/<model-name>/`.

Which layout applies is decided by **model name**
(`UNIFIED_REPO_MODELS` in `acestep/api/model_download.py`), not by the repo
id string. This is deliberate: an earlier version compared the repo id
against the hardcoded upstream string, which meant any mirrored bundle was
laid out one directory too deep and nothing was found at load time. If you
mirror the bundle, mirror it whole — all four components in one repo, as
`configs/model_repos/laki-muz.json` does.

## Mirroring the weights yourself

MIT permits redistributing these weights, including privately. To mirror:

```bash
huggingface-cli download ACE-Step/Ace-Step1.5 --local-dir ./mirror-bundle
huggingface-cli upload myorg/my-bundle ./mirror-bundle --private
```

Then add the four bundle component names to your overrides JSON, all
pointing at `myorg/my-bundle`.

Mirroring is worth doing for a production service regardless of branding:
it means availability no longer depends on a third party's public repo
staying up, and download bandwidth is under your own account's control.

See `LICENSE` and `NOTICE` for the attribution obligations that travel with
these weights and this code.
