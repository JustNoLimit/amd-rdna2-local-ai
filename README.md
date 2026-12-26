# Local AI on AMD RDNA2 (Radeon RX 6000) under Linux

A practical guide for running local LLMs on RX 6000 cards: what works, what breaks, how to fix it, and real numbers.

> Status: **draft**, December 2026. Tested on one card so far (RX 6700 XT 12 GB, gfx1031).
> Numbers in this guide are only ones we measured ourselves, unless a row says otherwise.
> Results from other RX 6000 cards are very welcome (see [Contributing results](#contributing-results)).

## Why this guide

RX 6000 cards are cheap on the used market and have 8–16 GB of VRAM, but the information on using them for AI is scattered and often out of date:

- AMD's current ROCm support list (ROCm 10.2.0) does not list any RX 6000 card. The only RDNA2 entries are the workstation Radeon PRO W6800 and V620 (gfx1030). ([ROCm system requirements](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html))
- Most prebuilt libraries and wheels ship kernels for gfx1030 only, so the RX 6700/6600/6500 families (gfx1031/1032/1034) need a workaround.
- Community benchmark tables cover the RX 6800/6900 (gfx1030) well, but have little or nothing for gfx1031 and smaller cards on ROCm.
- Large Mixture-of-Experts models that don't fit in VRAM behave very differently from small dense models, and most guides only cover the second case.

## 1. Which card do I have?

| Cards | Chip | LLVM target | VRAM |
|---|---|---|---|
| RX 6950 XT, 6900 XT, 6800 XT, 6800 | Navi 21 | gfx1030 | 16 GB |
| RX 6750 XT, 6700 XT, 6700 | Navi 22 | gfx1031 | 12 / 10 GB |
| RX 6650 XT, 6600 XT, 6600 | Navi 23 | gfx1032 | 8 GB |
| RX 6500 XT, 6400 | Navi 24 | gfx1034 | 4 / 8 GB |
| Ryzen 6000 / 7000 iGPUs (680M, Raphael) | Rembrandt / Raphael | gfx1035 / gfx1036 | shared |

Run the check script to see what your system reports (it changes nothing):

```
bash scripts/rdna2-check.sh
```

It reads the GPU target straight from the kernel (no ROCm needed), checks `/dev/kfd` access, looks for rocBLAS kernels built for your card in system ROCm, distro packages and pip-installed ROCm SDKs, shows the Vulkan device, and prints the pinned-memory limit (see [Known problems](#5-known-problems-and-fixes)).

## 2. Pick a path

| You want to... | Use | ROCm needed? |
|---|---|---|
| Chat with a model that fits in VRAM | llama.cpp or Ollama with **Vulkan** (Mesa RADV) | No |
| Run PyTorch / Triton code (training, research kernels) | ROCm PyTorch wheel + `HSA_OVERRIDE_GFX_VERSION` (gfx1031+) | Yes |
| Native ROCm libraries for gfx1031–gfx1036, no override | TheRock `gfx103X-all` pip wheels (nightly) | Yes |
| Run a large MoE model (30B+ total) that does not fit in VRAM | An engine that streams experts from RAM, for example [Strata](https://github.com/Niko1221/Strata) (has an RDNA2 path) | Yes |

## 3. Support status (December 2026)

What we checked, and where:

| Component | gfx1030 | gfx1031 | Source |
|---|---|---|---|
| ROCm 10.2.0 official list | Radeon PRO W6800 / V620 only | not listed | AMD docs (link above) |
| Ubuntu 26.04 `librocblas5` 7.1.0 | yes | **no** | checked on our machine |
| PyTorch `2.14.1+rocm7.2` wheel | yes | **no** | `torch.cuda.get_arch_list()` on our machine |
| TheRock nightly `rocm[libraries]` for `gfx103X-all` | yes | **yes** (gfx1030–gfx1036) | checked in `7.13.0a20260515` on our machine |
| Ollama (ROCm backend) | RX 6800 / 6900 listed | via override | [Ollama GPU docs](https://docs.ollama.com/gpu) |
| Ollama v0.40.26 bundled ROCm 7.2 rocBLAS | yes | **no**: without the override Ollama drops the GPU from ROCm | checked on our machine |
| Fedora ROCm packages | yes | **yes** (native gfx1031 build) | community report, **not verified by us** (see 6) |
| Vulkan (Mesa RADV) | yes | yes | works on our machine |

Notes:
- The TheRock `gfx103X-all` packages are nightly builds, not a supported release. When we read the index (26 Dec 2026), the newest build was `7.14.0a20260612`: the Linux gfx103X nightlies have been paused since June 2026, and the pull request to turn them back on ([TheRock #5719](https://github.com/ROCm/TheRock/pull/5719)) was still open and waiting for a rebase.
- `HSA_OVERRIDE_GFX_VERSION` has no effect on Windows. AMD does not plan to add an equivalent and is working on native support instead ([TheRock #1719](https://github.com/ROCm/TheRock/issues/1719)).

## 4. Setup

Tested on Ubuntu 26.04.1, kernel 7.0, Mesa 26.2. The in-kernel `amdgpu` driver is enough; you do not need AMD's DKMS driver for any path below.

### 4.0 Permissions (all paths)

```
sudo usermod -aG render,video "$USER"
# log out and back in, then:
ls -l /dev/kfd /dev/dri/renderD*
```

### 4.1 Vulkan (simplest)

```
sudo apt install mesa-vulkan-drivers vulkan-tools
vulkaninfo --summary        # should show "AMD Radeon RX ... (RADV NAVI2x)"
```

llama.cpp with Vulkan:

```
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Ollama uses its Vulkan backend by default when that backend is installed ([docs](https://docs.ollama.com/gpu)). On our gfx1031 card, Ollama v0.40.26 with no extra settings ran on Vulkan.

### 4.2 ROCm with the override (PyTorch and most prebuilt ROCm software)

For gfx1031–gfx1036, tell ROCm to treat the card as gfx1030:

```
export HSA_OVERRIDE_GFX_VERSION=10.3.0
```

This is an unsupported debug setting. In our tests it worked for PyTorch + Triton: the `flash-linear-attention` layer-norm test file passed on the RX 6700 XT (29 passed, 3 skipped) with PyTorch `2.14.1+rocm7.2`. Do not set it on a real gfx1030 card, and with several GPUs use the numbered form (`HSA_OVERRIDE_GFX_VERSION_0`, ...).

Ollama on ROCm instead of Vulkan:

```
HSA_OVERRIDE_GFX_VERSION=10.3.0 OLLAMA_VULKAN=0 ollama serve
```

llama.cpp with the distro ROCm (Ubuntu 26.04 packages `hipcc`, `libamdhip64-dev`, `libhipblas-dev`, `librocblas-dev`), built for gfx1030 and run with the override:

```
cmake -B build-hip -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DCMAKE_HIP_COMPILER=clang++-21 -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip -j
HSA_OVERRIDE_GFX_VERSION=10.3.0 build-hip/bin/llama-bench -m model.gguf -ngl 99 -fa 0
```

With this build, flash attention (`-fa 1`) crashed on our card (see [Known problems](#5-known-problems-and-fixes)). The TheRock build below did not.

### 4.3 Native gfx103X libraries (TheRock wheels, no override)

AMD's new build system publishes pip wheels per GPU family. The `gfx103X-all` family contains rocBLAS kernels for gfx1030–gfx1036:

```
python3 -m venv ~/rocm-venv
~/rocm-venv/bin/pip install --index-url https://rocm.nightlies.amd.com/v2/gfx103X-all/ "rocm[libraries,devel]"
```

Programs you build yourself may still pick up the distro's rocBLAS (which has no gfx1031 kernels). Point them at the wheel's libraries:

```
R=$(echo ~/rocm-venv/lib/python3.*/site-packages/_rocm_sdk_devel)
export LD_LIBRARY_PATH=$R/lib:$R/lib/llvm/lib:$LD_LIBRARY_PATH
```

llama.cpp built natively for gfx1031 with these libraries (no override needed):

```
export ROCM_PATH=$R HIP_PATH=$R
cmake -B build-hip-gfx1031 -DGGML_HIP=ON -DGPU_TARGETS=gfx1031 \
  -DCMAKE_PREFIX_PATH=$R -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip-gfx1031 -j
build-hip-gfx1031/bin/llama-bench -m model.gguf -ngl 99 -fa 0,1
```

Use `GPU_TARGETS=gfx1032` (and so on) for other RDNA2 cards.

## 5. Known problems and fixes

| Symptom | Cause | Fix |
|---|---|---|
| `hipErrorNoBinaryForGpu`, "invalid device function", or the program silently falls back to CPU | Library has no kernels for gfx1031/1032 | `HSA_OVERRIDE_GFX_VERSION=10.3.0`, or the TheRock `gfx103X-all` wheels, or Vulkan |
| llama.cpp built for gfx1030 dies with "Segmentation fault" right after it lists the GPU | gfx1030 binary on a gfx1031 card without the override | Set the override, or build for your own target with TheRock (4.3) |
| Ollama log says `dropping ROCm device — no rocblas support for gfx target gfx1031` and runs on CPU | Ollama's bundled rocBLAS has gfx1030 only, and Vulkan was turned off | Leave Vulkan on, or set `HSA_OVERRIDE_GFX_VERSION=10.3.0` |
| llama.cpp `-fa 1` aborts with `GGML_ASSERT(max_blocks_per_sm > 0) failed` in `fattn-common.cuh` | Seen with the Ubuntu 26.04 ROCm 7.1 build for gfx1030 + override; cause not investigated | Use `-fa 0` with that build, or the TheRock gfx1031 build, or Vulkan |
| Works in Python but your own binary fails on gfx1031 | Binary links the distro rocBLAS | Set `LD_LIBRARY_PATH` to the wheel's libraries (4.3) |
| "Permission denied" on `/dev/kfd` | User not in `render` group | 4.0 |
| MoE engine pins less RAM than expected | Kernel TTM limit `ttm.pages_limit` (by default about half of RAM; 15 GiB on our 32 GB box). Strata v0.2.36 capped its pinned tier at 12.86 GiB on our box. | Check with `rdna2-check.sh`. Raising the limit: **not tested yet** |
| Out of memory with a draft/MTP model on a 12 GB card | Default VRAM reserve too small | Strata: `--vram-reserve-mib 1400` worked for the DMTP5 draft model |
| Model "should fit" in 12 GB but OOMs | The desktop uses VRAM on the same card (about 0.35 GiB on ours) | Leave headroom, or run headless |
| Speed varies ±15% between runs | RAM nearly full, swapping | Close other programs; do one warm-up run before measuring |
| Triton kernel fails to compile | Kernel calls `tl.extra.cuda.libdevice` (CUDA only) | Use the portable `libdevice` import; report it upstream |

## 6. Measured numbers

Hardware: RX 6700 XT 12 GB (gfx1031), Ryzen 5 5600X, 32 GB DDR4-3200, PCIe 4.0 x16, NVMe SSD, Ubuntu 26.04.1, kernel 7.0. The card also drives the desktop.

"Prompt" = prompt processing (prefill), "Gen" = generation (decode), both in tokens per second.

### Large MoE models that do not fit in VRAM

| Engine | Model | Context | Prompt tok/s | Gen tok/s | Notes |
|---|---|---|---|---|---|
| Strata v0.2.35, prebuilt `linux-hip-rx6000` NemoChonk engine | Mistral 5 Nano, NemoChonk Compact pack (35.5 GiB, experts in RAM) | 32K | 153 (21K prompt) | 35–38 short, 23 code, 15 after 21K prompt | No draft model |
| same, with DMTP5 draft model | same | 32K | 155 (21K prompt) | 29–35 short, 28.5 code, 29.5 after 21K prompt | Needs `--vram-reserve-mib 1400` |
| Strata v0.2.36, stock | same | 32K | 241–279 (4K prompt), 257–286 (16K prompt) | 12–19 (noisy) | `bench`, 3 runs |
| PolyStrata | Swift-Qwen4-35B-A3B IQ4_XS (~18–19 GB) | 128K | 1150–1290 (22K prompt), ~1230 (50K) | 63–69 (22K), 58–65 (50K) | Server log |
| LAMQ (PyTorch + Triton on ROCm, local patches) | Qwen4-35B-A3B LookAtMyQuant 11.8 GB | — | ~63 (22K prompt in 349 s) | 12–13 short, 11.6 after 22K | Does not fit 12 GB as shipped; needs its LRU split mode |

### Small model that fits in VRAM: llama.cpp and Ollama

Model: Llama 2 7B Q4_0 (`llama-2-7b.Q4_0.gguf` from TheBloke/Llama-2-7B-GGUF, 3.56 GiB), the model the llama.cpp scoreboards use. llama.cpp commit `358311e` (26 Dec 2026), Ollama v0.40.26. Card at stock clocks and the default 186 W power limit, desktop running, measured 26 Dec 2026.

llama.cpp, `llama-bench -m llama-2-7b.Q4_0.gguf -ngl 99 -fa 0,1` (5 runs each; pp4096 with `-fa 1 -p 4096 -n 0 -r 3`):

| Backend | How it was built | FA | pp512 tok/s | tg128 tok/s | pp4096 tok/s |
|---|---|---|---|---|---|
| Vulkan (RADV, Mesa 26.2.4) | `-DGGML_VULKAN=ON` | off | 1210.7 ± 1.4 | 79.04 ± 0.02 | |
| Vulkan (RADV, Mesa 26.2.4) | `-DGGML_VULKAN=ON` | on | 1300.6 ± 0.5 | **84.70** ± 0.02 | 1157.7 ± 0.6 |
| ROCm, Ubuntu 7.1 packages, gfx1030 + override | 4.2 | off | 1164.7 ± 6.5 | 73.82 ± 0.02 | |
| ROCm, Ubuntu 7.1 packages, gfx1030 + override | 4.2 | on | crashed | crashed | |
| ROCm, TheRock 7.13 nightly, native gfx1031 | 4.3 | off | 1212.5 ± 15.7 | 74.41 ± 0.02 | |
| ROCm, TheRock 7.13 nightly, native gfx1031 | 4.3 | on | **1391.7** ± 2.8 | 80.04 ± 0.02 | 1163.3 ± 0.5 |

Ollama v0.40.26 through its API (`/api/generate`, 618-token prompt, 128 generated tokens, `num_ctx` 2048, temperature 0). The first of 4 runs is a warm-up and is left out; the prompt changes each run so it is not served from cache:

| Ollama setting | Backend it used | Prompt tok/s | Gen tok/s |
|---|---|---|---|
| no extra settings | Vulkan | 1214–1218 | 77.5–77.6 |
| `HSA_OVERRIDE_GFX_VERSION=10.3.0 OLLAMA_VULKAN=0` | ROCm (bundled 7.2), flash attention on | 1285–1292 | 72.4–73.2 |
| `OLLAMA_VULKAN=0`, no override | CPU (GPU dropped) | not measured | not measured |

What this means for a small model on an RX 6700 XT: Vulkan gives the fastest generation, the native gfx1031 ROCm build the fastest prompt processing, and the difference is within about 10%. Vulkan needs no ROCm at all.

For comparison (not our measurement): the llama.cpp Vulkan scoreboard lists another RX 6700 XT at 1051 pp512 and 83.9 tg128 on the same model ([discussion #10879](https://github.com/ggml-org/llama.cpp/discussions/10879)). The ROCm/HIP scoreboard ([#15021](https://github.com/ggml-org/llama.cpp/discussions/15021)) had no gfx1031 row when we read it, but a comment there from 3 Nov 2026 reports an RX 6700 XT built natively for gfx1031 with Fedora's ROCm 6.4.4 packages: 1239 pp512 / 70.3 tg128 without flash attention, 1419 pp512 with it. We have not verified that setup.

## 7. Contributing results

Please open an issue or pull request with:

1. The output of `bash scripts/rdna2-check.sh`.
2. The engine and its exact version or commit.
3. The model file name and quantization.
4. Prompt length, context size, and both prompt and gen speed.
5. Whether you used `HSA_OVERRIDE_GFX_VERSION`, TheRock wheels, or Vulkan.

For a number that others can compare, use the llama.cpp standard run:

```
llama-bench -m llama-2-7b.Q4_0.gguf -ngl 99 -fa 0,1
```

Planned: `scripts/rdna2-bench.sh`, which runs that benchmark on both Vulkan and ROCm and prints one table row.

## License

- The guide text (this README and other documentation) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- The scripts in `scripts/` are licensed under the MIT License, see [LICENSE](LICENSE).
