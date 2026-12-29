# hf-stats

**Find a Hugging Face model, pick the file your computer can run, and follow what changes. All from your terminal, no token needed.**

![hf-stats finding models, picking a file to download, and comparing two models over time](https://raw.githubusercontent.com/Zephyr4772/hf-stats/main/docs/demo.gif)

```sh
pip install hf-stats
hf-stats help
```

On Windows, use `py -m pip install hf-stats`. If you have [uv](https://docs.astral.sh/uv/), `uvx hf-stats help` runs it without installing.

## What it's for

**What can my computer run?**

```sh
hf-stats fits            # shows the choices
hf-stats fits chat       # or image, video, transcribe, speak, music
hf-stats fits chat --20  # list 20 instead of the top 5
hf-stats fits chat --context 32k  # leave room for longer chats
```

**Which of these files do I download?** `pick` checks your memory, marks one, and prints the command to run it.

```sh
hf-stats pick Qwen/Qwen2.5-7B-Instruct
```

**Which of these is gaining ground?**

```sh
hf-stats compare Qwen/Qwen3-0.6B openai-community/gpt2 --days 90
```

**What changed in the models I use?** Add them once, then run `hf-stats watch` whenever you like.

```sh
hf-stats watch Qwen/Qwen3-0.6B
```

## Commands

| Command | What you get |
|---|---|
| `hf-stats help` | Every command, with examples |
| `hf-stats fits [kind]` | Popular models your computer can run (`--20` lists 20 instead of 5, `--offload` also counts models split between GPU and normal memory, `--context 32k` leaves room for longer chats, `--all`, `--ram 16`, `--vram 8`) |
| `hf-stats find words` | Models, datasets or Spaces (`--task`, `--max-params 7B`, `--license mit`, `--type space`) |
| `hf-stats pick owner/repo` | The GGUF file that suits your computer, and how to run it (`--ram 16`, `--vram 8`, `--offload`, `--context 32k`) |
| `hf-stats watch [owner/repo]` | Follow a repo, or see what changed since an earlier day (`--remove`) |
| `hf-stats owner/repo` | Downloads, likes, size, parameters, files, commits, discussions, lineage, papers |
| `hf-stats history owner/repo` | Downloads or likes over time (`--days 30`, `--all`, `--metric likes`) |
| `hf-stats compare a/x b/y` | Two to five repos side by side (`--days 90` adds downloads over time) |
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
- **Trends** compare the average downloads per day in the last 30 days with the 30 before.
- **Whether a model fits is an estimate**: file size plus 10% and 0.5 GB, keeping a quarter of normal memory free. Large images need more, and fitting isn't the same as fast. GPU memory is only detected for NVIDIA cards and Apple Silicon; for others, use `--vram`.
- **`fits chat` and `pick` leave room for the conversation**, 8K tokens unless you set `--context`. They work that out from the shape of the model's layers. In `fits`, `+` marks models where it couldn't, and `≤` marks designs it doesn't know, which may need less.
- **Tok/s is a rough guess** from memory speed and model size. On a GPU, about three in four community results were within 1.5 times of it. Split or in normal memory it varies far more, so you get a range, and some computers fall outside it. Laptop GPUs and models it can't judge show a dash when unsure.
- **`fits` only judges what it can measure.** Chat models are judged as 4-bit versions. Image and video models are never marked as certain, and repos that hold only part of a model, or several versions of one, are listed as unknown.
- **The order in `fits` is a rule of thumb**, not a quality test. Chat models go by size, age and popularity; without a GPU, extra size counts for less because it is slow.
- **`pick` only covers GGUF files**, the format Ollama, LM Studio and llama.cpp use. If the author has none, it uses a popular conversion and says whose it is.
- **Lineage and linked repos are self-declared** in model cards, so they are incomplete.
- **Parameter counts** need safetensors or GGUF metadata. Older repos often have neither.
- **`1,000+`** means counting stopped there.
- **Badges are snapshots.** They don't update themselves.

Looking at a repo with hf-stats shouldn't add to its download count. It never requests the files [Hugging Face counts](https://huggingface.co/docs/hub/models-download-stats). The one time it opens a model file is for `fits chat` and `pick`, which read the short description at the start of `transformers` weights, and those aren't among the counted files.

## Privacy and tokens

A token is optional. With one, you can see your own private and gated repos and get higher rate limits. hf-stats uses `HF_TOKEN` or your `hf auth login`, sends it only to Hugging Face, and never writes it to disk.

Your watchlist is one file on your computer. Your memory size is never sent anywhere.

`history` and `compare --days` send the repo's name to modelpulse.ifsp.dev, an independent service. Private repo names are never sent. To contact only Hugging Face, use `--no-third-party`, which needs a larger install:

```sh
uvx "hf-stats[files]" history openai-community/gpt2 --no-third-party
```

Without a token, Hugging Face allows 500 API requests per five minutes; `show` uses about ten. Answers are cached for ten minutes on your machine, including private repos you look at. Use `--no-cache` to skip that.

## If it can't connect

Office and college networks and some antivirus programs replace security certificates. hf-stats also accepts the certificates your system trusts, so it works where those are installed properly. If `pip` itself reports `CERTIFICATE_VERIFY_FAILED`, try another network.

## Development

```sh
uv sync
uv run pytest            # offline
uv run pytest -m live    # against the real Hub
uv run ruff check
```

`core/` does all fetching, caching and analysis. `cli/` only displays what core returns. A web app built on the same core is planned.

Not affiliated with Hugging Face. [MIT license](LICENSE).
