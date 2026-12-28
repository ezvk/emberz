# Emberz

[Ember](https://github.com/Kryzern/ember-engine) on two GPUs, on Linux, with a console that shows what your VRAM is doing.

![VRAM of both GPUs as voxels while the model writes](docs/voxels.gif)

*One block is 32 MiB. The wave follows the pass through the layers, slowed down: a real one takes about 30 ms. Recorded on an RTX 5070 Ti and an RTX 5060 Ti running Muse Glimmer 1.5 30B at 6 bits per weight.*

Ember is a very fast CUDA engine for one 16 GB card. This fork runs a Glimmer that needs two. Everything here is about Glimmer; the Qwen4 and Inkling engines are Ember's, see [its README](README-ember.md).

## What it adds

**Both GPUs work at the same time.** Splitting a model by layers makes the cards take turns. Here each MLP is cut by channels instead, so the second card computes its share while the first one computes the rest. No peer-to-peer needed.

| 6 bpw, 131K context | Time per round |
|---|---:|
| Split by layers (`EMBER_FRONT_LAYERS=16`) | 35.8 ms |
| Shared MLPs (`EMBER_MLP_SHARE=14`) | **28.4 ms** |

**Edited conversations restart close to the edit.** Agents rewrite their history: they drop old tool results, compact, retry. Ember then read the whole prompt again. Emberz keeps 8 snapshots in system RAM and restarts from the closest one, with the same output token for token.

| Time to first token | Before | Now |
|---|---:|---:|
| History changed near the end (57K tokens) | 18.7 s | **3.2 s** |
| History changed in the middle (51K tokens) | 16.6 s | **6.7 s** |
| New conversation, same system prompt (27K tokens) | 8.2 s | **3.5 s** |

"Before" is this fork with 3 snapshots, on the same two cards.

**A web page.** `GET /` has a chat and the console: VRAM by use, live speed, reading time, accepted draft tokens, context. It keeps counts and timings, never the text of a request. The interface is in French for now.

![The console during a reply](docs/console.png)

**Smaller things:** a limit on thinking tokens (`--reasoning-budget`), a Linux build script, and kylegrahammatzen's open pull requests for Ember (stop when the client disconnects, `finish_reason: length`, errors for unreadable images).

## Numbers

RTX 5070 Ti (PCIe 5.0 x16) + RTX 5060 Ti (PCIe 4.0 x4), 6 bpw, DFlash-2 drafter, 262K context, `EMBER_MLP_SHARE=15`, single runs, greedy.

| Prompt | Task | Decode | Time per round |
|---:|---|---:|---:|
| 175 | Python code | 219 tok/s | 30.2 ms |
| 97K | Python code | 217 tok/s | 33.7 ms |
| 195K | Three hidden codes (all found), then a story | 76 tok/s | 37 ms |

Speed depends mostly on how many draft tokens are accepted: about 7 per round on code, 3 on prose.

Two costs to know about:
- **Reading a new prompt is slower than with a layer split:** 104K tokens take 39 s instead of 28 s.
- **Do not fill the first GPU to the brim.** Encoding an image needs up to 150 MiB of free VRAM, and fails without it.

## Run it

You need two NVIDIA GPUs with 16 GB, the CUDA 13 toolkit, and Python 3.10+ with `pillow` and `numpy` for images.

```bash
src/glimmer/build_glimmer.sh

hf download Honkware/Muse-Glimmer-1.5-30B-exl3-6.0bpw --local-dir glimmer-6bpw
hf download Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-2.8bpw --local-dir dflash2
hf download Kryzern/Ember-Glimmer-1.5-30B model-vision-exl3.safetensors --local-dir vision

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export EMBER_DFLASH2=$PWD/dflash2/model.safetensors
export EMBER_VISION_PATH=$PWD/vision/model-vision-exl3.safetensors
export EMBER_FRONT_DEVICE=1 EMBER_MLP_SHARE=15
python3 ember_glimmer_serve.py --model glimmer-6bpw --max-context 262144
```

Then open <http://127.0.0.1:19125/>, or point any OpenAI client at `http://127.0.0.1:19125/v1`.

| Setting | Meaning |
|---|---|
| `EMBER_FRONT_DEVICE` | The second GPU |
| `EMBER_MLP_SHARE=n` | It computes n/39 of every MLP (1 to 38). Each step moves about 380 MiB off the first GPU |
| `EMBER_FRONT_LAYERS=n` | Layer split instead: the first n layers go to the second GPU |
| `--reasoning-budget n` | Thinking tokens per reply before the answer is forced |

To choose `n`: start at the lowest value that fits and leaves 250 MiB free on the first GPU. With these two cards, each step beyond 14 adds about 1 ms per round.

Tested on NixOS with the two cards above, and nothing else. The Windows build has not been tried with these changes.

## Credits

The engine, its kernels and its speed are [Kryzern's work](https://github.com/Kryzern/ember-engine). Models quantized by [Honkware](https://huggingface.co/Honkware) and Kryzern. The Linux build script comes from [Doomertapes' port](https://github.com/vrgamesandarchive/ember-engine). The changes in this fork were written with Claude Code.

## License

MIT, like Ember: see [LICENSE](LICENSE), copyright (c) 2026 Kryzern. The changes in this fork are under the same license.
