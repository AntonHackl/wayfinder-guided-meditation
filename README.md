# WAYFINDER Guided Meditation MVP

> **Hardware requirement:** This MVP runs its language model locally and needs powerful GPUs. The tested configuration was **two 46-GB NVIDIA A40 GPUs on a gx26 node**. It runs Qwen3-32B in bf16 with tensor parallelism across both GPUs.

This repository contains a local, CLI-only proof of concept for constrained, personalized, mindfulness-informed guided meditation. It is not therapy, a crisis service, a clinical tool, or a decision-making system.

The generator uses versioned technique cards, participant-authored context, deterministic validation, semantic validation, and bounded regeneration. If repeated validation fails, it ends without producing a meditation.

## Prerequisites

- Conda (or a compatible Conda environment manager)
- A CUDA-compatible NVIDIA GPU environment with sufficient memory for Qwen3-32B; the tested setup is the dual-A40 configuration above
- Access to download `Qwen/Qwen3-32B` from Hugging Face

The project has been tested with Python 3.12. Kokoro, the optional local text-to-speech backend, does not support Python 3.13.

## Install

Clone the repository and work from its root:

```bash
git clone https://github.com/AntonHackl/wayfinder-guided-meditation.git
cd wayfinder-guided-meditation
conda env create -f environment.yml
conda activate wayfinder-mvp
```

The environment installs the CLI, vLLM, and optional Kokoro text-to-speech support.

By default, model downloads and Hugging Face metadata are stored in `.cache/huggingface` inside the repository. To use another location, set `WAYFINDER_HF_CACHE_DIR` before starting the server and before generating an exercise:

```bash
export WAYFINDER_HF_CACHE_DIR=/path/to/huggingface-cache
```

## Run

Start the local vLLM server in one terminal:

```bash
conda activate wayfinder-mvp
./start_vllm.sh
```

The launcher uses the tested Qwen3-32B bf16 configuration with two GPUs. On gx26, it also disables NCCL peer-to-peer transport and vLLM custom all-reduce because they can cause two-GPU initialization deadlocks on that host. These workarounds are specific to the tested environment and may not be necessary elsewhere.

In a second terminal, activate the same environment and generate an exercise:

```bash
conda activate wayfinder-mvp
wayfinder generate --input examples/scenario.json --output-dir runs/example
```

Generate an audio meditation with local Kokoro text-to-speech:

```bash
wayfinder generate --input examples/scenario.json --output-dir runs/example-audio --tts
```

The command writes `script.json` and `run_manifest.json`. With `--tts`, it also writes `meditation.wav`. Generated files go under `runs/`, which is ignored by Git.

To validate a script without starting the model server, use the checked-in example:

```bash
wayfinder validate --script examples/validated_script.json
```

To validate a generated script, replace that path with `runs/example/script.json`.

## Included example meditation

The [`example_meditation/`](example_meditation/) directory contains a complete generated example: its input [`scenario.json`](example_meditation/scenario.json), resulting [`script.json`](example_meditation/script.json), and synthesized [`meditation.wav`](example_meditation/meditation.wav). It demonstrates a long, high-guidance open-monitoring meditation.

## Optional background music

Text-to-speech works without music. To mix a background track into generated audio, create `sample_music/` in the repository root and add one or more MP3 files. The generator selects one track at random. This directory is intentionally ignored by Git so that users can supply only audio they are permitted to use.

## Failure behavior and privacy

The generator retries an invalid candidate at most five times after the initial attempt, including detected validation failures in each retry prompt. If all six attempts fail, it exits with code 1, writes `failure_manifest.json`, and does not synthesize audio.

Raw scenario text and raw model output are not written by default. `--save-debug` writes them for troubleshooting and may therefore write sensitive participant-authored text.
