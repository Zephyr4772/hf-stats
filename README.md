# hf-stats

**Detailed stats for any Hugging Face model, dataset or Space, in your terminal. No token needed.**

![hf-stats showing a model, its download history and its family tree](https://raw.githubusercontent.com/Zephyr4772/hf-stats/main/docs/demo.gif)

```sh
uvx hf-stats Qwen/Qwen2.5-0.5B-Instruct
```

That runs it without installing, using [uv](https://docs.astral.sh/uv/). To keep it: `uv tool install hf-stats` or `pip install hf-stats`.

## Commands

| Command | What you get |
|---|---|
| `hf-stats owner/repo` | Downloads, likes, size, parameters, files, commits, discussions, lineage, papers |
| `hf-stats history owner/repo` | Downloads or likes over time (`--days 30`, `--all`, `--metric likes`) |
| `hf-stats compare a/x b/y` | Two to five repos side by side |
| `hf-stats tree owner/repo` | What it was built from and what was built on it (`--top 10`, `--depth 2`) |
| `hf-stats me username` | Totals for a user or organization |
| `hf-stats badge owner/repo -o badge.svg` | An SVG badge (`--metric likes`, `params`, `size`, `downloads-all`) |

Repos can be ids, links, or prefixed like `datasets/rajpurkar/squad` and `spaces/mteb/leaderboard`. If a model, a dataset and a Space share an id, use `--type`.

Every command takes `--json`. Unknown values are `null`, with the reason under `missing`. Errors go to stderr as JSON, with exit code 1.

```sh
hf-stats openai-community/gpt2 --json | jq .downloads_30d
```

## What the numbers mean

hf-stats never fills in a number it doesn't have. Missing values show as a dash and estimates are marked.

- **Downloads are requests, not people.** For models, each request for certain files counts ([details](https://huggingface.co/docs/hub/models-download-stats)). For datasets, requests from one address within five minutes count once ([details](https://huggingface.co/docs/hub/datasets-download-stats)).
- **Spaces have no download or visit counts.** Hugging Face doesn't publish them.
- **History starts on 2024-07-29**, and daily downloads on 2025-02-27. Hugging Face only publishes current counts, so history comes from [Model Pulse](https://huggingface.co/datasets/modelpulse/model-pulse-data) (Apache 2.0), which runs about a day behind and skips repos with almost no activity.
- **Some days are missing.** Downloads across a gap are shown as a daily average and marked as estimates.
- **Lineage and linked repos are self-declared** in model cards, so they are incomplete.
- **Parameter counts** need safetensors or GGUF metadata. Older repos often have neither.
- **`1,000+`** means counting stopped there.
- **Badges are snapshots.** They don't update themselves.

Looking at a repo with hf-stats doesn't add to its download count: it never requests the repo's files.

## Privacy and tokens

A token is optional. With one, you can see your own private and gated repos and get higher rate limits. hf-stats uses `HF_TOKEN` or your `hf auth login`, sends it only to Hugging Face, and never writes it to disk.

`history` sends the repo's name to modelpulse.ifsp.dev, an independent service. Private repo names are never sent. To contact only Hugging Face, use `--no-third-party`, which needs a larger install:

```sh
uvx "hf-stats[files]" history openai-community/gpt2 --no-third-party
```

Without a token, Hugging Face allows 500 API requests per five minutes; `show` uses about ten. Answers are cached for ten minutes on your machine, including private repos you look at. Use `--no-cache` to skip that.

## Development

```sh
uv sync
uv run pytest            # offline
uv run pytest -m live    # against the real Hub
uv run ruff check
```

`core/` does all fetching, caching and analysis. `cli/` only displays what core returns. A web app built on the same core is planned.

Not affiliated with Hugging Face. [MIT license](LICENSE).
