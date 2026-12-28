# Windows Vulkan inference verification

## Windows v0.73 — split model image workflows

The Windows x64 ZIP SHA-256 is `c02060d2d199a6e5df457a6affcc0614c09b9ca840eb6f3f73f6f3194bc2a8e9`. The extracted launcher, both JARs and the three checked DLLs matched their staged copies. The inference DLL SHA-256 is `936d64c866a76958cd5dbb482830f6d0e273deca7eca98afb85fa1c7e1283174`. The package scan found no CUDA, PyTorch, Python or ONNX Runtime binaries.

### Image workflow checks

Each run starts the extracted `SDV-NUI.exe --mcp` with a clean home, system-only PATH, offline mode and `CUDA_VISIBLE_DEVICES=-1`. The driver requires a hardware Vulkan device with `cuda=false` and `dry_run=false`. These runs use an RTX 3090, Sequential offload, a 3 GiB weight budget, VAE tiling, Euler, Automatic schedule and seed 7025. The budget governs weight placement. The process also needs memory for the graph, adapters and image buffers.

- **img2img** uses a fox among white flowers and a red panda figurine in a yellow coat as the two inputs. Both requests specify 512 × 512, strength 0.75 and the same prompt about a fox among sunflowers. Changing just the input must change the decoded pixels.
- **Hires** starts at 384 × 384 and runs a second Latent pass at 576 × 576, strength 0.5, three steps. Check the two sampling runs in `launcher.log` as well as the saved image size.
- **LoRA** compares 512 × 512 outputs with the same prompt, steps, CFG and seed. Model Keyword is off. The driver compares hashes of decoded BGR pixels to exclude PNG metadata. The native trace records how many adapter tensors were applied.

| Model | Steps / CFG for img2img and Hires | SafeTensors adapter | Weight | Applied tensors | Input change / adapter change |
| --- | --- | --- | --- | --- | --- |
| FLUX.1 schnell Q4_K | 4 / 1 | `pvc-shnell-7250+7500` | 1 | 988 / 988 | 66.745 / 33.842 |
| FLUX.1 dev Q4_K | 8 / 1 | `realism_lora_comfy_converted` | 1 | 152 / 152 | 58.479 / 14.212 |
| FLUX.2 Klein 9B distilled Q4_0 | 4 / 1 | `dever_orange_splatter_illustration_f2k_9b` | 1 | 224 / 224 | 31.323 / 77.215 |
| Qwen Image Q4_0 | 6 / 4 | `Qwen-Image-Lightning-4steps-V2.0-bf16` | 1 | 2160 / 2160 | 48.422 / 50.871 |
| Anima Base v1.0 | 8 / 4 | `anima_base_stcarol_v3_r64_750_OFFICIAL` | 0.85 | 1428 / 1428 | 53.922 / 34.766 |

The last column shows mean absolute differences across the 512 × 512 RGB channels on a scale of 0–255. The first value compares the two img2img sources, the second compares LoRA off and on. These are checks for a change in output. They do not measure quality. Qwen Image used four steps and CFG 1 for **both** sides of the Lightning comparison. The other LoRA comparisons used the steps and CFG in the table. The [v0.72 table](#packaged-generation) lists the FLUX and Qwen component files.

All 25 outputs were inspected. The Klein adapter changed a locomotive scene into orange and black artwork. At four steps the Qwen Image baseline looked blurry, while Lightning resolved the teapot and cup. One concurrent schnell LoRA run stopped with `RAM weight capacity exceeded` during host memory pressure. The entire five-image schnell check passed when run separately with the same settings. On a shared machine, run one check at a time and leave Windows commit headroom.

Anima Base v1.0 uses Qwen3 0.6B Base and the Qwen Image VAE. Before the fix, `lora_te_layers_*` targeted CLIP and loading failed after the diffusion model accepted the adapter. The new mapping preserves Qwen3 attention and MLP projection names. The run applied 840 diffusion and 588 text tensors. The text trace repeats for the two conditioning calls, so the count includes each component once.

The v0.72 schnell control produced **identical pixels** for both source images at four steps and strength 0.75. Rounding retained the entire schedule, including the first sigma of 1 that replaced the source with noise. In v0.73, a partial flow edit that would keep all steps builds one extra schedule step and discards the first sigma. Both runs still sampled four steps. All 262,144 pixels differed between the two v0.73 edits. Explicit strength 1 keeps the full schedule.

Additional Hires checks used the same packaged executable.

- Klein 9B combined the orange illustration LoRA with Latent Hires at a requested 520 × 520. The trace recorded 224/224 tensors in both passes. The PNG measured 520 × 520 after restoring the requested size from the model's aligned canvas.
- FLUX.1 schnell used Lanczos with independent conditioning, four steps at strength 0.9 and a revised prompt. The 576 × 576 image showed poppies in place of sunflowers.
- Anima Base also ran 20 + 8 steps at 512 × 512 → 768 × 768 and second-pass strength 0.45. The illustration showed the fox's eyes and distinct petals. The shorter watercolor test had softer edges.

The same package also produced inspected DPM++ 2M / Karras images of a fox among white flowers with SD1.5 (`animekawa_v10`, 512 × 512, Auto with a 5 GiB budget) and SDXL (`animagine-xl-3.1`, 640 × 640, Sequential offload with 3 GiB). Both ran 12 steps at CFG 7. All 87 Vulkan worker tests passed on Java 25.

### Reproducing the image checks

Use the following command with PowerShell 7.2 or later and local files. The optional feature mode uses fixed comparison sizes. Omitting `-Lora` runs the existing single-image check.

```powershell
$run = @{
    Executable = 'C:\apps\SDV-NUI\SDV-NUI.exe'
    Checkpoint = 'D:\models\diffusion_models\flux1-schnell-q4_k.gguf'
    Family = 'Flux'
    Profile = 'flux'
    VramMode = 'sequential_offload'
    VramBudgetGib = 3
    VaeTiling = $true
    Steps = 4
    CfgScale = 1
    Lora = 'D:\models\lora\pvc-shnell-7250+7500.safetensors'
    LoraPrompt = 'A pvc figure of a small red panda wearing a yellow raincoat, on a round white stand, studio lighting'
    InitImage = 'D:\inputs\fox.png'
    SecondInitImage = 'D:\inputs\panda.png'
}
.\scripts\dev\check_vulkan_package.ps1 @run
```

Use `-LoraSteps` and `-LoraCfg` to override sampling for both members of the LoRA comparison. The driver writes paths, settings, dimensions and pixel hashes to `result.json`. The adapter files are external to the ZIP.

## Windows v0.72 — sharing an RTX 3090

The Windows x64 ZIP SHA-256 is `f9e8596a92f22818c47768776daef8c722166aff932fb57b3b16d51ffd4580e6`. The extracted launcher, both JARs, stable-diffusion.dll, ggml-vulkan.dll and ncnn.dll matched the staged build. The native inference DLL SHA-256 is `8e33bc3eca287767f0965ffe6be5ee10510a69289ea3d8e780ef603afd3ee613`. The package scan found no CUDA, PyTorch, Python or ONNX Runtime binaries.

### Packaged generation

Each check launched the extracted `SDV-NUI.exe --mcp` with a fresh home and only Windows and System32 on PATH. The client set `CUDA_VISIBLE_DEVICES=-1`, requested the checkpoint in the first `txt2img` call and checked that `get_status` returned `Vulkan0: NVIDIA GeForce RTX 3090`, `cuda=false`, `dry_run=false` and `vram_budget_gib=3`. The prompt was “Watercolor illustration of a red fox in a sunlit forest among white daisies” with seed 7025. The table uses 1024 × 1024, Sequential offload, tiled VAE decoding and the profile defaults for sampling, steps and CFG.

| Diffusion file | Text encoder files | VAE | Euler steps / CFG | Sampling / decode |
| --- | --- | --- | --- | --- |
| `flux1-schnell-q4_k.gguf` | `clip_l.safetensors`, `t5-v1_1-xxl-encoder-Q4_K_M.gguf` | `ae.safetensors` | 4 / 1 | 25.87 s / 5.35 s |
| `flux1-dev-q4_k.gguf` | `clip_l.safetensors`, `t5-v1_1-xxl-encoder-Q4_K_M.gguf` | `ae.safetensors` | 20 / 1 | 139.18 s / 5.78 s |
| `flux-2-klein-9b-Q4_0.gguf` | `Qwen3-8B-Q4_K_M.gguf` | `flux2-vae.safetensors` | 4 / 1 | 32.57 s / 3.97 s |
| `Qwen_Image-Q4_0.gguf` | `Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf` | `qwen_image_vae.safetensors` | 20 / 4 | 399.56 s / 10.12 s |

The worker loaded ggml-vulkan.dll and vulkan-1.dll. No CUDA library appeared in the module lists captured during these jobs. All four PNGs showed the red fox, forest and white flowers. In the 20-step Qwen image the fox had clearly defined eyes and fur, unlike the four-step test below.

The three FLUX variants also completed at 1024 × 1024 with Auto placement and a 5 GiB budget. For schnell and dev the PNGs matched the corresponding 3 GiB runs byte for byte. Klein 9B produced a different PNG with the same recognizable composition.

To reproduce a run with your own paths, place encoders in `text_encoders` next to the `diffusion_models` directory. Use a sibling `vae` directory or supply an override. Leave `-Steps` unset to test the profile default. The script checks the loaded component names, decodes the file to verify its dimensions and writes a report and log to a new directory in `outputs/vulkan-package-checks`.

```powershell
$run = @{
    Executable = 'C:\apps\SDV-NUI\SDV-NUI.exe'
    Side = 1024
    VramBudgetGib = 3
    VramMode = 'sequential_offload'
    VaeTiling = $true
    GenerationTimeoutMinutes = 45
}
.\scripts\dev\check_vulkan_package.ps1 @run -Checkpoint D:\models\diffusion_models\flux1-schnell-q4_k.gguf -Family Flux -Profile flux
.\scripts\dev\check_vulkan_package.ps1 @run -Checkpoint D:\models\diffusion_models\flux1-dev-q4_k.gguf -Family Flux -Profile flux
.\scripts\dev\check_vulkan_package.ps1 @run -Checkpoint D:\models\diffusion_models\flux-2-klein-9b-Q4_0.gguf -Family 'Flux.2 klein' -Profile klein9 -Components @{klein9=@{vae='D:\shared\vae\flux2-vae.safetensors'}}
.\scripts\dev\check_vulkan_package.ps1 @run -Checkpoint D:\models\diffusion_models\Qwen_Image-Q4_0.gguf -Family 'Qwen Image' -Profile qwen_image -Components @{qwen_image=@{vae='D:\shared\vae\qwen_image_vae.safetensors'}}
```

### Memory pressure and small weight transfers

Another process occupied about 14 GiB of the 24 GiB adapter. With v0.71 and automatic placement, a 1024 × 1024 FLUX.1 schnell run was stopped after five minutes during sampling. Windows had reported about 3.3 GiB of shared GPU memory for the worker. The follow-up checks used the same seed (7025), Euler, tiled decoding and 512 × 512 output.

| Check | First run | Second run | Sampling time | PNG comparison |
| --- | --- | --- | --- | --- |
| FLUX.1 schnell, 4 steps, CFG 1 | Model offload | Auto with 4 GiB budget | 108.76 s → 22.35 s | Both SHA-256 values start with `9e3e69b7c730` and match in full |
| Qwen Image, 4 steps, CFG 4, Auto with 5 GiB budget | Original loader | Updated loader | 102.65 s → 47.58 s | Both SHA-256 values start with `3c20544f42a3` and match in full |

These are individual measurements with a shared GPU. The FLUX comparison changed both placement and budget. The Qwen comparison held the worker, model files and generation settings fixed and replaced only the inference DLL. The native loader used to wait up to 200 ms between progress checks even for small tensor batches. The [loader patch](../native/stable-diffusion/streaming-progress.patch) joins the loading threads immediately for batches of up to 64 tensors and retains the final progress update. The Qwen four-step images were very bright and lacked fine detail.

At 1024 × 1024, two Qwen Image runs with a 5 GiB budget stopped during sampling with `RAM graph capacity exceeded`. The first used Auto and the second used Sequential offload. The completed run used Sequential offload, a 3 GiB budget and fewer concurrent jobs. On Windows the loader checks both physical memory and system commit headroom. If either runs low, try a smaller [VRAM budget](WINDOWS_VULKAN.md#share-the-gpu-with-another-application) and reduce concurrent workloads. The budget covers managed weights and working buffers. The worker could exceed the configured value, so these runs do not establish a minimum card size.

### Regression checks

The same 3 GiB and Sequential offload settings produced SD1.5 animekawa_v10 at 512 × 512 and SDXL animagine-xl-3.1 at 640 × 640. Both used DPM++ 2M, Karras, 12 steps and CFG 7. Both inspected images showed the requested fox and white flowers. Reading SDXL from a network share was slow with this setting.

A single MCP session selected Klein 4B → Klein 9B → FLUX.1 schnell → FLUX.1 dev → Qwen Image → Klein 9B. At each switch the client checked the family, checkpoint and components returned by both `set_model` and `list_models`. Klein switched between Qwen3 4B and Qwen3 8B, and selecting 9B after Qwen Image restored the FLUX.2 VAE. These were selection checks. The image runs above each used a fresh process.

The incremental sbt test run reported 1,361 passes, 28 skips and zero failures. The JavaFX check opened the Japanese settings dialog, changed the VRAM budget from automatic to 5 GiB, saved, reopened, cancelled another edit and restored automatic budgeting. It also checked component fields for every profile.

## Windows v0.71 — model profiles and progressive disclosure

The Windows x64 build used JDK 25.0.5, sbt 2.0.12, Visual Studio 2026 and glslc from Vulkan SDK 1.4.328.1. The native build enabled SD_VULKAN, disabled both SD_CUDA and GGML_CUDA and compiled ncnn 20261020 with Vulkan. The ZIP SHA-256 is `03a01fc6bc391d39827c477d5ac5b1f70e4b9062c4baca684d864dc17659ec6f`. After extraction, the launcher, both JARs, stable-diffusion.dll, ncnn.dll and ggml-vulkan.dll matched the staging files. Package inspection found no CUDA, PyTorch, Python or ONNX Runtime binaries.

An earlier local build loaded ggml-vulkan.dll but omitted stable-diffusion.cpp's Vulkan kernels. The MOSS Qwen3.5 INT8 ConvRot encoder then crashed in ggml-vulkan even in a fresh worker. Switching the storage mode did not help. Enabling the sd.cpp shader build fixed that reproduction. The build now checks for the ConvRot and linear INT8 registrations in the DLL. The corrected DLL SHA-256 is `3fce74b936d447f3d55d5f82517e320f990a816ea594bc2c59845548df0edd51`.

The extracted launcher used MCP stdio with a fresh home, only Windows and System32 on PATH, and CUDA_VISIBLE_DEVICES set to -1. The server reported `cuda=false` and `Vulkan0: NVIDIA GeForce RTX 3090`. During Anima inference the worker loaded ggml-vulkan.dll, vulkan-1.dll, ggml's host libraries and stable-diffusion.dll. No CUDA library appeared in the worker process.

To repeat one launch from the repository with PowerShell 7.2 or later, supply the executable and checkpoint paths. The script creates a fresh home under `outputs/vulkan-package-checks` and saves `launcher.log` and `result.json` with the PNG path, SHA-256, device, loaded model and settings. For split models, pass the [profile ID](WINDOWS_VULKAN.md#split-models) to check the worker's advertised support, required components and any explicit filenames. Inspect the PNG as well.

```powershell
.\scripts\dev\check_vulkan_package.ps1 -Executable C:\apps\SDV-NUI\SDV-NUI.exe -Checkpoint D:\models\checkpoints\anima-base-v1.0.safetensors -Family Anima -Profile anima
```

The worker-level tests used seed 7025 and a red fox among white flowers. Anima Base v1.0, Anima Aesthetic v1.1, MOSS-Image SFT INT8 ConvRot, Z-Image Turbo Q4_K and FLUX.2 Klein 4B Q4_0 produced 512 × 512 images. SD1.5 animekawa_v10 ran at 448 × 448 and SDXL animagine-xl-3.1 at 640 × 640. The images were inspected for recognizable subjects and color. A missing Anima encoder failed before replacing the loaded model. A subsequent Automatic VAE selection retained the original model token.

The final extracted executable ran the following sequence over one MCP stdio connection with no engine restart. The first request specified the unloaded Z-Image checkpoint in `txt2img`, omitting sampler, steps and CFG. The other requests used `set_model`. The client checked the loaded family, component filenames, PNG dimensions and infotext. All six images showed the requested fox in a forest. The SDXL image placed a small fox facing away among bright trees.

| Checkpoint | Side | Euler steps | CFG | Components |
| --- | ---: | ---: | ---: | --- |
| Z-Image Turbo Q4_K | 512 | 9 | 1 | Qwen3 4B Instruct 2507 Q4_K_M and ae |
| Anima Base v1.0 | 512 | 20 | 4 | Qwen3 0.6B Base and Qwen Image VAE |
| animekawa_v10 | 512 | 12 | 6 | SD1.5 single file |
| animagine-xl-3.1 | 640 | 12 | 5 | SDXL single file |
| FLUX.2 Klein 4B Q4_0 | 512 | 4 | 1 | Explicit Qwen3 4B Instruct 2507 Q4_K_M and FLUX.2 VAE paths |
| MOSS-Image SFT INT8 ConvRot | 512 | 10 | 3 | Qwen3.5 9B INT8 ConvRot, FLUX.2 VAE and external tokenizer |

The PowerShell check above also generated an Anima Aesthetic v1.1 image with eight steps. The Japanese desktop launched from the same extracted package and generated Anima Base v1.0 at 512 × 512, Euler, 12 steps and CFG 4. The packaged ncnn executable ran the converted NudeNet detector on Vulkan. A zero-valued RGB tensor at 320 × 320 produced 46,200 float outputs. This checks the runtime and model shape, without measuring detection accuracy.

The initial aggregate test caught two outdated expectations for a Windows path and new protocol field. After correction, the protocol/settings, worker, UI, engine and MCP reruns reported 855 passing tests and 13 skips. The final estimate-pane adjustment passed a further 17 UI tests. The JavaFX checks exercised the English and Japanese generation forms, expanding and collapsing the secondary controls, component overrides, cancellation and automatic selection. See [model families](vulkan-parity.md#model-families) for unverified combinations.


## Windows v0.70 — Multi-Concept T2I-Zero

The native CBS fixture matched an independent percentile and token-window calculation. CTNMS matched the independent Gaussian score and Value gather within `4.9e-9`. All 76 Vulkan worker tests and six Incantations plugin tests passed, including the CTNMS clock through a PAG interval and base-to-Hires predictor arguments.

On Radeon 780M, masked SD1.5 runs at 512 × 512 kept every unmasked source pixel. CBS and CTNMS changed the edit separately, an unreachable window matched all pixels of ordinary generation, and CTNMS EMA reproduced the same-seed edit exactly on a second request. T2I-Zero retained 16 EMA layers per CFG branch into regular Hires at the same size. Changing the target size triggered the EMA shape mismatch.

SDXL ran the comma-backtracking fixture with high explicit token indices and an empty negative prompt at 512 × 512. The short repeated-color prompt produced strong saturation and banding. CBS and CTNMS with PAG completed both regular Latent Hires and independent Img2Img Hires Fix at 576 × 576 on SD1.5 and 448 × 448 on SDXL. The initial 576 × 576 SDXL attempt reached the host RAM guard. The images were inspected.

The staged `SDV-NUI.exe` ran CBS and CTNMS together over MCP on Radeon 780M with both SD1.5 and SDXL. Both jobs reported `cuda=false` with a system-only PATH, wrote the settings into the PNG, and preserved every unmasked pixel. The short combined SD1.5 run lost subject detail inside the mask. The Windows ZIP SHA-256 is `fbd35bc5c03996b277dcf7e3e2e1ec5833a82369f203b347ffb3cd98e2befbc6`. Its launcher, desktop JAR, Vulkan worker JAR and inference DLL matched the tested staging files byte for byte.

## Windows v0.69 — Incantations S-CFG

An independent two-dimensional reference matched the native projected attention maps within `2.02e-7` and the final spatial residual within `1.4e-7`. The fixture compared full attention propagation with query-row blocking across three blocks, including a shorter last block. All 75 Vulkan worker tests and six Incantations plugin tests passed.

The final DLL ran masked SD1.5 and SDXL at 512 × 512 on Radeon 780M. On SD1.5 with Euler a, the inactive window matched ordinary generation pixel for pixel. The active window used one attention pair at R=1 and 16 at R=4, and the two outputs differed inside the mask. SDXL with Euler logged 70 pairs at R=4. The runs preserved each unmasked pixel. The short SDXL runs showed visible banding in the edit. A same-seed four-step Euler a comparison reproduced the banding with S-CFG disabled.

The staged `SDV-NUI.exe` ran both checkpoints on Radeon 780M through MCP with a system-only PATH. Both reported `cuda=false`, preserved every unmasked pixel, and stored the S-CFG scale and R in the output PNG. The generated images were inspected. The Windows ZIP SHA-256 is `5cd7b5960c0850c86eabd92bfb718db6b3e7e56d267ffa113d738731d2b05d45`. Its launcher, desktop JAR, Vulkan worker JAR and inference DLL matched the tested staging files.

The final DLL ran both 576 × 576 Hires paths on Radeon 780M with SDXL, S-CFG, SEG, PAG/SANF and the CFG Scheduler. Both images were inspected. RTX 3090 ran both 832 × 832 Hires paths before query-row blocking was added. Final 3090 retests encountered host-memory exhaustion and Vulkan device loss during ordinary generation.

## Windows v0.68 — Incantations PAG and SANF

The native SANF calculation matched an independent reflect-Gaussian and per-pixel channel-softmax reference across 160 values in two rectangular batches. The maximum absolute error was `1.2e-7`. A tied softmax selected the CFG residual.

On RTX 3090, SDXL masked img2img at 768 × 768 with Euler reproduced the hook-disabled image when the window was unreachable. Additive PAG and SANF produced different edits. Moving additive PAG to the last evaluation changed the result again. Repeating SANF with the same seed reproduced every pixel. Every image retained the original RGB values outside the mask.

Radeon 780M also ran both modes and the inactive comparison with SD1.5 at 512 × 512 using Euler a. RTX 3090 combined SANF, SEG and the Linear CFG Scheduler in both regular Latent Hires and the independent Img2Img Hires Fix at 832 × 832. Visual inspection found a hard boundary with zero mask blur and strong saturation in the short independent refinement. All 74 Vulkan worker tests and six Incantations plugin tests passed.

The staged `SDV-NUI.exe` ran additive PAG on Radeon 780M and SANF on RTX 3090 through MCP with a system-only PATH. Both reported `cuda=false`, preserved every unmasked pixel and stored the PAG mode and scale in the PNG. The Windows ZIP SHA-256 is `d30a3475572f962e4ac192ef37fdfa7976322b1a0209f197b8dc1eb1539d7ee0`. Its launcher, desktop JAR, Vulkan worker JAR and inference DLL matched the tested staging files byte for byte.

## Windows v0.67 — Incantations Smoothed Energy Guidance

A native numerical check compared the middle-attention Query graph on two rectangular batches with an independent two-dimensional reflection convolution and a spatial mean. With blur exponents 0.5, 2.5 and 11, the maximum absolute error was `1.19e-7`. The same check confirmed that an out-of-window evaluation and a non-middle attention region returned the original Query.

The Java 25 worker ran masked SD1.5 at 512 × 512 on Radeon 780M with Euler a and masked SDXL at 768 × 768 on RTX 3090 with Euler. An unreachable SEG window reproduced every baseline pixel. Active finite Gaussian and spatial mean settings changed the edit, and repeating the finite setting reproduced every pixel. Both GPUs retained all unmasked source RGB values.

RTX 3090 also completed regular Latent Hires and the separate Img2Img Hires Fix at 832 × 832 with SEG and the Linear CFG Scheduler combined. The independent refinement after a text-only base ran four evaluations at its own denoise setting after six base evaluations. The images were inspected. Zero mask blur left a visible boundary in the masked edits, and the short independent refinement showed strong color saturation.

The staged `SDV-NUI.exe` ran both models through MCP with a system-only PATH, reported `cuda=false`, wrote the SEG fields into the PNG and preserved every unmasked pixel. All 73 Vulkan worker tests and six Incantations plugin tests passed. The Windows ZIP SHA-256 is `f6e33f7ff23eddd2f3e8d6339e84e235958c9490b67ba67aba3dd0e7d77cb121`. The archived launcher, desktop JAR, worker JAR and inference DLL matched the tested files byte for byte.

## Windows v0.66 — Incantations CFG Scheduler

All 17 curves matched the legacy Python implementation at two interior steps within 0.000001. The tests also exercised interval snapping, a longer Hires schedule with signed values, numeric and text activation flags, and the first two evaluations using step zero.

On Radeon 780M with SD1.5 at 512 × 512 and RTX 3090 with SDXL at 768 × 768, masked Euler img2img with Constant matched the hook-disabled image pixel for pixel. At the same seed, Interval matched an independent per-evaluation CFG sequence of `[1, 1, 6, 6, 6, 6, 6]`. The scheduled output changed the edited region and preserved every unmasked pixel.

RTX 3090 ran both regular Latent Hires paths with four base steps and eight refinement steps. The Linear schedule reached negative CFG values in the second pass. Both results preserved the resized source wherever the resized mask was zero. The SDXL stress test showed severe color banding in the edited region.

The separate Img2Img Hires Fix on RTX 3090 used five refinement steps and CFG 4 after an eight-step base with CFG 6. Its Constant result matched the disabled result pixel for pixel at 832 × 832. The staged Windows executable ran Interval through MCP on Radeon 780M with Euler a and RTX 3090 with Euler. Both reported `cuda=false`, recorded the schedule in the PNG, and preserved every unmasked pixel. The generated images were inspected.

All 71 Vulkan worker tests and six Incantations plugin tests passed. The ZIP SHA-256 is `9f4916276c53cc36a6f06b15d3c55488623e92398b27576a3bf72eb28d35bac8`. The archived launcher, desktop JAR, worker JAR and inference DLL matched the tested staging files.

## Windows v0.65 — PyTorch checkpoint and GGUF selection

The Vulkan worker loaded an SD1.5 PyTorch ZIP `.ckpt` on Radeon 780M at 512 × 512 and an unquantized F16/F32 SDXL `.gguf` on RTX 3090 at 768 × 768. Both checkpoints were made from the same weights as the original SafeTensors fixtures. Independent decoding of a CLIP-L projection matrix and a layer-norm bias matched the output of the new extract function byte for byte. The extractor rejected an incorrect tensor shape and handled cancellation before opening the checkpoint.

Changing the Aesthetic blend weight from 0.25 to 1.0 with the same seed changed both masked images and preserved every unmasked channel. The images were inspected. Zero mask blur left a visible boundary in the short test runs.

An SDXL SafeTensors copy with canonical CLIP-L names also ran on RTX 3090 through native extraction. Compared with the GGUF run at the same seed and weight, the mean absolute difference inside the mask was 2.65 per 8-bit channel. Both formats preserved all unmasked pixels. The native read completes its current loading call before cancel returns.

The staged `SDV-NUI.exe` resolved the `.ckpt` and `.gguf` names through MCP, generated on both adapters with `cuda=false`, wrote the slerp settings and embedding fingerprint, and preserved all unmasked pixels. All 69 Vulkan worker tests and 14 aesthetic plugin tests passed. The ZIP SHA-256 is `c0e544d457d4c4273fc9f4459c1234668a6f9010d54a1e853712e205d58b29a6`. The archived launcher, desktop JAR, worker JAR and inference DLL matched the tested staging files.

The same v0.65 executable also ran masked Aesthetic Gradients with Q8_0 GGUF checkpoints built from `animekawa_v10` and `animaPencilXL_v500`. Radeon 780M generated SD1.5 at 512 × 512 and RTX 3090 generated SDXL at 768 × 768, both with `cuda=false`. Each image kept all unmasked pixels and recorded the style settings and embedding fingerprint. Both images were inspected. For each checkpoint, all 589,824 values of one quantized CLIP-L query projection matched an independent FP32 decode of the GGUF blocks byte for byte.

## Windows v0.64 — Aesthetic Gradients with LoRA

An independent CPU PyTorch check formed a rank-two Q-projection delta and applied the fixture's alpha and adapter weight before three Adam updates. On Radeon 780M, maximum absolute loss differences were 0.000357 for SD1.5 and 0.000456 for SDXL. On RTX 3090 the SDXL difference was 0.000084 at the first step and 0.003500 at the third. The same merged weights feed the Aesthetic style projection before training.

Masked img2img compared no LoRA with a real fixed-weight adapter at 0.65 using the same seed. Radeon 780M used SD1.5 and `20_yui`, and RTX 3090 used SDXL and `alraune_v1_illustrious_b-000007`. Both changed the masked area and preserved every unmasked RGB channel. The worker logged 216 and 198 applied CLIP-L adapter tensors respectively. The input mask had zero blur and left visible seams in the comparison images.

The staged `SDV-NUI.exe` repeated masked LoRA generation through MCP on both adapters with `cuda=false`. The run logs showed LoRA deltas applied before training and a trained CLIP-L overlay loaded for inference. Both PNGs retained every unmasked pixel and recorded the aesthetic embedding fingerprint. The images were inspected.

All 69 Vulkan worker tests and 14 aesthetic plugin tests passed. The ZIP SHA-256 is `2652557ee2c19350e9c81958e64849c08bc4a6ab9cd3a09d4b5977eadf3b72d9`. The archived launcher, desktop JAR, worker JAR and inference DLL matched the tested staging files.

## Windows v0.63 — Aesthetic Gradients with ControlNet and Hires

Matched-seed masked img2img ran with a balanced Canny unit on Radeon 780M using SD1.5 at 512 × 512 and RTX 3090 using SDXL at 768 × 768. Removing the unit or changing the Aesthetic blend weight from 0.85 to 0.01 changed the generated region on both adapters. All three comparisons on each adapter preserved every unmasked RGB channel.

RTX 3090 also ran SD1.5 from 512 × 512 to 576 × 576 through built-in Latent Hires and through the separate Img2Img Hires Fix. Both used Canny and different prompts for the two passes. The Latent Hires result preserved the Lanczos-resized source wherever the resized mask was zero. Radeon 780M ran built-in Lanczos Hires with the same prompt in both passes and reused one trained overlay. The separate refinement operates on the resized result of the base pass. The short test images were inspected. Zero mask blur left visible edges on the masked images.

The staged `SDV-NUI.exe` ran the separate Img2Img Hires Fix through MCP on Radeon 780M with SD1.5 at 576 × 576 and on RTX 3090 with SDXL at 832 × 832. Both used Canny and a different refinement prompt. The runtime reported `cuda=false`, loaded two distinct CLIP-L overlays and wrote the embedding fingerprint and refinement settings to the PNG. The short packaged outputs retained a recognizable subject with visible texture artifacts.

All 69 Vulkan worker tests and 15 aesthetic and Img2Img Hires plugin tests passed. The ZIP SHA-256 is `c6fa30988ce15b6c3c5bbd36169562b202c4459a2393095e3015dd5779b3fd0f`. The archived launcher, desktop JAR, worker JAR and inference DLL matched the tested staging files.

## Windows v0.62 — Aesthetic text interpolation

Both Vulkan adapters projected the first style chunk and trained CLIP-L for three Adam steps with an interpolated target. Independent CPU PyTorch used the same checkpoint tensors, tokens and fractions. At fraction 0.35 with SD1.5, the maximum absolute loss differences were 0.000128 on Radeon 780M and 0.000249 on RTX 3090. At fraction 1.0 with SDXL, they were 0.000162 and 0.002650 respectively. The largest difference came at the first SDXL step on RTX 3090. The v0.61 inference DLL returned an explicit unsupported error for a nonzero style fraction when paired with the new worker.

The staged `SDV-NUI.exe` generated masked SD1.5 img2img on Radeon 780M and masked SDXL img2img on RTX 3090 through MCP with `cuda=false`. The PNGs recorded the style text, fraction and embedding fingerprint. Both retained every RGB channel outside the mask. The images were inspected. The 780M image showed a visible edge at the zero-blur test mask.

All 68 Vulkan worker tests and 14 aesthetic plugin tests passed. The ZIP SHA-256 is `4b91060da873aeb195471e4ea6255ae517fa34785d80187d0a67491b548fd1ba`. The archived launcher, desktop JAR, worker JAR and inference DLL matched the tested staging files.

## Windows v0.61 — Aesthetic Gradients in img2img

An isolated full CLIP-L training run updated 196 parameter tensors on Vulkan with each adapter. Three Adam iterations moved the SD1.5 loss from −0.245517 to −0.560078 on RTX 3090 and the SDXL loss from −0.231040 to −0.381057 on Radeon 780M. The maximum absolute difference from independent CPU PyTorch was 0.000731 for SD1.5 and 0.000571 for SDXL.

Direct masked jobs produced different pixels inside the mask at blend weights 0.25 and 1.0. All pixels outside the mask matched the source. The staged `SDV-NUI.exe` used the trained CLIP-L overlay and wrote the embedding fingerprint to PNG infotext in masked SDXL on RTX 3090 and masked SD1.5 on Radeon 780M. Both selected Vulkan with `cuda=false`. An incorrect fingerprint was rejected, and interrupting a 100-step training job after its first progress event cancelled the native call.

A separate unmasked SDXL img2img job on RTX 3090 used positive personalization with an empty negative prompt. The masked and unmasked outputs were inspected. The short unmasked run rendered a recognizable fox with strong saturation and visible texture artifacts.

All 67 Vulkan worker tests and 14 aesthetic plugin tests passed. The ZIP SHA-256 is `d01c3369d02b9ae9119a4b16bdeb85d94a0a2bd6e8c7a4e1ce285ae8ebef3115`. The archived launcher, desktop JAR, worker JAR and inference DLL matched the tested staging files.

## Windows v0.60 — Composable LoRA layer counts

The staged `SDV-NUI.exe` ran masked img2img through MCP with `cuda=false` on RTX 3090 with SDXL and Radeon 780M with SD1.5. Active LoRA evaluations counted 788 layers and 192 layers respectively, matching independent counts of the adapters' U-Net tensor groups. Branches with zero weight reported zero layer evaluations. PNGs and plots were inspected, and the generated images matched the v0.59 runs pixel for pixel.

A 512 × 512 SDXL Heun run on RTX 3090 counted 1,576 layer evaluations for a branch when the solver evaluated it twice in one step. A synthetic SD1.5 adapter with both weight and bias deltas for a single GroupNorm layer counted one application per branch and preserved the same image pixels before and after the counting fix. All 65 Vulkan worker tests and the Composable LoRA plugin test passed.

The ZIP SHA-256 is `8c881f5323f781248a74ee7a0690f006585cb0c5326df2ca134e511d31b0e774`. The archived launcher, desktop JAR, worker JAR and inference DLL matched the tested staging files.

## Windows v0.59 — Numeric Composable LoRA commands

The staged `SDV-NUI.exe` ran masked img2img over MCP at 768 × 768 with SDXL on RTX 3090 and at 512 × 512 with SD1.5 on Radeon 780M. Both reported `cuda=false`. A numeric `#cmd` selected weight 0.45 for the first two steps and 0.225 for the last three. Both traces reported zero for the other branches. The native log showed one runtime U-Net adapter initialization per run. Every pixel outside each mask matched the source.

The shared and separate U-Net paths produced identical pixels in a fixed-seed 512 × 512 SDXL comparison on RTX 3090. A separate 768 × 768 run used nine distinct nonzero weights with one runtime U-Net adapter initialization. At 576 × 576, a Latent Hires test checked fresh command clocks and weights for both the positive and the negative branches. The images and plots were inspected.

All 65 Vulkan worker tests and the Composable LoRA plugin test passed. The Clip I/O real SD1.5 regression produced the same pixels as its independent Torch conditioning fixture.

The ZIP SHA-256 is `ed199229417e43278ed156dc35f80cf061a1607be917aee3d7d8c2d5361772a6`. The archived launcher, desktop JAR, worker JAR and inference DLL matched the tested staging files.

## Windows v0.58 — Composable LoRA weight plots

The staged `SDV-NUI.exe` returned the generated image and a 1200 × 680 plot PNG through MCP for masked SDXL img2img at 768 × 768 on RTX 3090 and SD1.5 img2img at 512 × 512 on Radeon 780M. Both reported `cuda=false` and preserved every source pixel outside the mask. Each trace recorded a U-Net adapter weight of 0.45 in the selected branch at steps 1 and 2, zero thereafter, and zero in the other evaluated branches. The short runs showed distortions inside the masked area.

Direct SDXL on RTX 3090 verified that an adapter window beyond the last step reported zero weight for each evaluation. Two 576 × 576 Latent Hires runs verified independent base and refinement clocks at CFG 1 and CFG 6. CFG 1 skipped the negative branch. The CFG 6 run used 12 base steps and 8 Hires steps and produced a recognizable watercolor fox. The trace reports the count of model evaluations per row.

All 60 Vulkan worker tests, 46 engine tests and the Composable LoRA plugin test passed. One engine test was skipped. The ZIP SHA-256 is `196566862116ce432c7370ac9f80f7bc5fa3ab59463778d7384a3d03a5f371bc`. The archived launcher, desktop JAR, worker JAR and inference DLL matched the tested staging files.

## Windows v0.57 — Composable LoRA step controls

Direct masked SDXL img2img at 768 × 768 on RTX 3090 and SD1.5 at 512 × 512 on Radeon 780M produced different edited pixels for early and late LoRA windows. A window beyond the pass matched the branch without an adapter pixel for pixel on both devices. RTX 3090 reproduced the early-window seed exactly. These cases retained all source pixels outside the mask, and the images were inspected.

On RTX 3090, a separate 512 × 512 SDXL run exercised an increasing ramp and alternating an adapter with an empty slot. The runs differed inside the mask and preserved its exterior. A 576 × 576 Latent Hires pass also used a separate timed branch assignment. The short SDXL cases showed visible distortions inside the edit. An earlier 768 × 768 ramp run reached the host-memory guard while packaging was active.

All 59 Vulkan worker tests and the Composable LoRA plugin test passed. The tests cover inclusive fractional endpoints, repeated adapter weights for text encoding, alternating choices, the Hires offset and the legacy img2img step denominator.

The staged `SDV-NUI.exe` ran both masked jobs through MCP with the default Model Keyword configuration, a system-only PATH and `cuda=false`. RTX 3090 used DPM++ 2M and Radeon 780M used Euler. The PNGs retained the scheduled LoRA bracket and every unmasked pixel. The ZIP SHA-256 is `1e1b4bef8476c3d4f06a726efde7da9de440928fb462655f0859888c4fe1d465`. The archived launcher, desktop JAR, worker JAR and inference DLL matched the tested staging files.

## Windows v0.56 — Static Composable LoRA

RTX 3090 tested masked SDXL at 768 × 768 with a U-Net-only SafeTensors adapter. Radeon 780M tested masked SD1.5 at 512 × 512 with an adapter covering both text and U-Net. Moving the same LoRA between two AND branches changed the edited region on both GPUs. Returning to the original branch reproduced the same seed pixel for pixel. All unmasked source pixels matched.

RTX 3090 also tested the negative adapter switches and a separate branch assignment for the 832 × 832 Latent Hires pass. A two-adapter job applied standard LoRA to one branch and LoKr to another, logged both sets of matched tensors and kept the unmasked image pixel-exact. The images were inspected, and all 57 Vulkan worker tests and the Composable LoRA plugin test passed.

The staged `SDV-NUI.exe` ran both masked jobs through MCP with the default Model Keyword configuration, a system-only PATH and `cuda=false`. RTX 3090 used DPM++ 2M and Radeon 780M used Euler. Both PNGs preserved the original branch tag and settings, and every unmasked source pixel matched. The native log confirmed application of the selected adapter at runtime.

The ZIP SHA-256 is `be011e3f95811190806710e4250e10dac25936ec68153e3db790ef4ea6cd8848`. The archived launcher, desktop JAR, worker JAR and inference DLL matched the tested staged files byte for byte.

## Windows v0.55 — Characteristic Guidance

Direct masked SDXL img2img on RTX 3090 at 768 × 768 and SD1.5 on Radeon 780M at 512 × 512 exercised the native characteristic solver. The corrected output differed inside the edit, and both adapters retained every unmasked pixel. The one-iteration fallback matched ordinary img2img pixel for pixel. RTX 3090 also reproduced the corrected seed exactly, matched the disabled job at CFG scale 1, matched the fallback with an empty negative prompt and exercised three quantile bands per latent channel.

RTX 3090 exercised 832 × 832 Latent Hires, 576 × 576 Lanczos Hires and a two-evaluation window with reuse. The Lanczos path keeps built-in resizing in FP32. The complete Lanczos fallback image still differed at the pixel level from the ordinary end-to-end Hires route. The four-step, CFG 10 stress cases showed color artifacts with ordinary and corrected sampling. All 52 Vulkan worker tests and four Characteristic Guidance plugin tests passed. The images were inspected. [Characteristic Guidance paper](https://proceedings.mlr.press/v235/zheng24f.html).

A separate eight-step SDXL run at CFG 6 converged in five iterations and retained the recognizable fox and meadow in both outputs. The two masked images differed inside the edit and matched outside it.

The staged `SDV-NUI.exe` ran both masked models over MCP with a system-only PATH and `cuda=false`. The first evaluation converged in six iterations on RTX 3090 and five on Radeon 780M. Both PNGs recorded the CHG parameters and preserved unmasked RGB. The ZIP SHA-256 is `1cfe531dcddfa63af25fbbd67ed61da12832febef949c22f8d38425bf1eb4a16`. The archived launcher, application JAR, worker JAR and inference DLL matched the staged files.

## Windows v0.54 — Graph image dimensions

Vulkan graph img2img now prepares the input image, generation mask and conditioning images at the model's internal canvas size. The worker restores the requested dimensions before compositing with the original mask. Latent Hires uses an internally aligned target as well.

Direct LLuL tests on RTX 3090 with SDXL returned 800 × 776 for plain and masked img2img and 864 × 808 for Latent Hires. Radeon 780M with SD1.5 returned 544 × 520 and 608 × 552 respectively. Both masked runs retained every source RGB channel outside the mask. The images were inspected, and all 49 Vulkan worker tests passed.

The staged `SDV-NUI.exe` repeated both masked jobs through MCP on a system-only PATH with `cuda=false`. The ZIP SHA-256 is `af52a082c688e19e9bceea5d83b8fe47e7000651c4da531a110eab6f0077ca3b`. The archived launcher, desktop JAR, worker JAR and inference DLL matched the verified staged files byte for byte.

## Windows v0.53 — LLuL

The staged `SDV-NUI.exe` ran the LLuL output-layer hook through MCP `img2img` on Radeon 780M with SD1.5 at 512 × 512 and on RTX 3090 with SDXL at 768 × 768. Both runs used weight 0.15 and a system-only PATH, reported `cuda=false`, recorded LLuL settings in the PNG and preserved every RGB channel outside the img2img mask.

The ZIP SHA-256 is `34d1ae2bda957c7d8aa131b9161ae18840e993fab005325bba8d872600421ebf`. The archived launcher, desktop JAR, worker JAR and inference DLL matched the staged files byte for byte.

Direct tests on RTX 3090 exercised the region coordinates, spherical blending, bicubic antialiasing and the four advanced layer types. The `OUT03` filter ran ten region operations per active evaluation. Zero weight, an unreachable start and an unmatched filter preserved the baseline. A black LLuL blend mask matched the graph with no active layer, and the same-seed replay matched exactly. A seven-step sliced Heun run applied LLuL on evaluation eight with automatic Max Steps. A 576 × 512 SD1.5 test distinguished area from fixed average pooling in the U-Net's odd-width middle blocks.

An 832 × 832 SDXL Latent Hires run on RTX 3090 applied LLuL in both sampling passes. An earlier concurrent run reached the runtime's host-memory guard at the second pass. All 48 Vulkan worker tests and seven LLuL plugin tests passed. The images were inspected. Strong output-layer blending at weight 1 produced color artifacts in the selected region on both adapters. Two direct SDXL requests at 776 × 768 and 800 × 768 hit an encoded-latent shape mismatch during image preparation.

## Windows v0.52 — ControlNet-LLLite

The ZIP SHA-256 is `5656197d6b5f02fe6df292bc5dd1d7ea40a03f9c6ec017d76038c578d039500b`. Using a system-only PATH, the staged `SDV-NUI.exe` found the named Canny adapter through the model catalog and accepted its hint through MCP. The worker reported Vulkan with `cuda=false` on both adapters. Both PNGs recorded the adapter and kept every unmasked pixel. The ZIP contains the tested launcher, worker JAR and native inference DLL byte for byte.

RTX 3090 tested SDXL masked img2img at 768 × 768 and Radeon 780M at 512 × 512 with the published Canny adapter. Both logged 136 applied projections per evaluation and kept all unmasked RGB values. On RTX 3090, changing the hint or narrowing the timestep window changed the edited region. The original hint reproduced its image exactly after intervening changes. The published Depth adapter also ran using an RGB test input, which checked the model path and its effect on the output. The four-step 780M comparison showed pronounced saturation inside the edit with and without the adapter. The images were inspected.

RTX 3090 also tested Reference-only together with LLLite, a separate zero-strength baseline with an empty negative prompt, a reversed interval, fallback to the init image and both hint sources in ordinary Hires. Zero strength reproduced normal Hires pixel for pixel. The nine-channel SDXL Inpaint checkpoint ran a separate 832 × 832 Latent Hires test. Another 832 × 832 test ran LLLite and ordinary Canny through the separate Img2Img Hires Fix. All 45 worker tests passed. The test weights were supplied externally. [Canny adapter](https://huggingface.co/kohya-ss/controlnet-lllite/blob/d14d1353be5a2326229d83e14f9b3c11f3a671bd/controllllite_v01032064e_sdxl_canny.safetensors) · [Depth adapter](https://huggingface.co/kohya-ss/controlnet-lllite/blob/2de0a69f3f27645acc62ba8167203f9d09635f8d/controllllite_v01008016e_sdxl_depth_anime.safetensors).

## Windows v0.51 — Agent Attention

The ZIP SHA-256 is `6d871d8f9ea4578da96791f98efb62607021ebf37931246e481f3696f65e2a64`. The staged `SDV-NUI.exe` ran masked img2img over MCP with SD1.5 on Radeon 780M and SDXL on RTX 3090 using a system-only PATH. It reported Vulkan with `cuda=false`, logged agent-token use, recorded Agent Attention settings in the PNG and preserved every unmasked pixel on both adapters. The archive contains the tested launcher, worker JAR and inference DLL byte for byte.

The worker tested masked SDXL at 768 × 768 on RTX 3090 and SD1.5 at 512 × 512 on Radeon 780M. Native traces recorded ten and five layers respectively using agent tokens. SDXL also exercised ordinary attention on merged tokens, switched stage in FP32, stopped the hook after two evaluations, repeated a same-seed run exactly, and used the hook only during an 832 × 832 Latent Hires pass. Both GPUs preserved the source outside the mask. Test images were inspected. Masked SD1.5 also ran Agent Attention with Canny on RTX 3090 and Reference only with Canny on Radeon 780M. Additional RTX 3090 runs completed Agent Attention with Canny in the ordinary 576 × 576 Hires pass and with the nine-channel SDXL Inpaint checkpoint at 832 × 832. Disabled stages, missing Hires and a depth limit that excluded all SDXL attention layers each matched an unmodified unmasked img2img run pixel for pixel. Hires-only also matched an unmodified run through the separate Img2Img Hires Fix. All 43 worker tests and five Agent Attention plugin tests passed.

## Windows v0.50 — Reference only

The ZIP SHA-256 is `aa8c4b162ae40ace9e345ae4dff09c64086094cdb52521f5e4e92232e06fc338`. The staged `SDV-NUI.exe` accepted a base64 reference over MCP, generated masked SDXL img2img on RTX 3090 with a system-only PATH, recorded the settings in the PNG and preserved every unmasked pixel. The trace showed the reference self-attention path in 70 layers of each CFG branch. The archive contains the tested launcher, worker JAR and inference DLL byte for byte.

Direct tests used SDXL at 768 × 768 on RTX 3090 and SD1.5 at 512 × 512 on Radeon 780M. Both ran masked img2img and kept the original RGB outside the edit. Zero weight made reference selection a no-op. On RTX 3090, changing the reference or style fidelity changed the edited region. Replaying the original reference matched all pixels. The SDXL Inpaint checkpoint with nine U-Net input channels also passed, and standard SDXL completed a latent Hires pass at 832 × 832. Radeon 780M logged 16 reference self-attention layers per branch. All 41 worker tests passed.

## Windows v0.49 — DeepCache and Fast Mode

The ZIP SHA-256 is `387dced983db138a660837ae738f624ea696d0eb6fb93179bbcedb51b3ee71d9`. The staged `SDV-NUI.exe` ran masked SDXL img2img over MCP on RTX 3090 and masked SD1.5 img2img on Radeon 780M with a system-only PATH and reported `cuda=false`. The sampler logged reuse from all three caches and recorded Fast Mode settings in the PNG. Every unmasked pixel matched the input. The ZIP contains the tested launcher, worker JAR and native inference DLL byte for byte.

Direct worker tests used masked SD1.5 at 512 × 512 on Radeon 780M and SDXL at 768 × 768 on RTX 3090. The logs recorded skipped deep U-Net blocks and first- and second-order forecasts. Radeon 780M ran the shorter interval with contraction 0.65. RTX 3090 also ran branch 1 and an 832 × 832 latent Hires pass. Both GPUs retained every unmasked pixel and reproduced the same-seed output with all four Fast Mode hooks. Inspected SDXL output showed pronounced color artifacts in the short extrapolation run. All 39 worker tests and five Fast Mode plugin tests passed.

## Windows v0.48 — T-GATE

The ZIP SHA-256 is `08ba3928b5eac5310df4184030f312089b6df2006d719e370f2165801eb99064`. The staged `SDV-NUI.exe` ran masked SDXL img2img through MCP on RTX 3090 with a system-only PATH. It saved and reused 70 cross-attention outputs, recorded the gate step in the PNG, and preserved every unmasked pixel. The ZIP contains the tested worker JAR and native DLL byte for byte.

Radeon 780M tested SD1.5 at 512 × 512 and reused 16 outputs. RTX 3090 tested SDXL at 768 × 768 with Euler, Heun and CFG 1, plus 832 × 832 Latent Hires with scheduled CFG. The nine-channel SDXL Inpaint checkpoint also reused 70 outputs and preserved all unmasked pixels. Radeon 780M verified separate img2img Hires Fix and masked Canny ControlNet. A same-seed job with an intervening change to the prompt and seed reproduced the original gated image. All 37 worker tests passed.

In a warmed RTX 3090 comparison with 14 effective Euler evaluations at 768 × 768, three alternating runs per setting had a median worker time of 9.41 s with the gate beyond the schedule and 10.09 s with gate step 4. Median native sampling times were 4.94 s and 5.11 s. Same-device cache saves queue their copies before synchronizing. The batched and synchronous copies produced identical RGB in the Radeon 780M ControlNet check.

## Windows v0.47 — CD Tuner

The ZIP SHA-256 is `d02e740ed57c5a6ac197b1edaf44df24306433c64584c96b7511484bd81dac23`. The staged `SDV-NUI.exe` processed `<cdt:d1=3;col1=1>`, additional AlwaysOn values and a 768 × 768 mask through MCP on RTX 3090 with a system-only PATH. The PNG stored the effective `CDT` fields, and every unmasked source pixel matched. The ten-step output retained the fox and meadow. A three-step check with stronger settings produced color artifacts in the edited region. The ZIP contains the tested Java worker and native DLL byte for byte.

Direct worker tests compared a same-seed stopped-detail control with Detail and Contrast 1, the denoised color shift, a two-region Color Map, and both VAE saturation controls on SD1.5 at 512 × 512 on Radeon 780M and SDXL at 768 × 768 on RTX 3090. Each setting altered only the masked region, and the stopped control replayed exactly after active tuning. RTX 3090 also ran the detail hook with a nine-channel SDXL Inpaint checkpoint and the built-in SDXL Latent Hires pass at 832 × 832. Radeon 780M ran the separate img2img Hires Fix and one detected ADetailer face with Apply once on and off. Representative outputs were visually inspected. All 36 worker tests, nine CD Tuner plugin tests and 35 MCP metadata tests passed.

## Windows v0.46 — Fooocus Inpaint

The Windows ZIP SHA-256 is `f05760d224ed0bd8a5b63e3bbddd87517770584a98d01a790264bbaf29e7c962`. The Java 25 worker used the original Fooocus v2.6 patch and head with `animaPencilXL_v500` at 768 × 768 on Radeon 780M and RTX 3090. Both PNGs retained every pixel outside the mask and were visually inspected. The worker reported `cuda=false` on both GPUs. An independent archive read matched all 14,400 exported head values and eleven sampled weights after dequantization and FP16 merging.

On RTX 3090, the same seed produced distinct results with Fooocus disabled, with the weight deltas alone and with the head active throughout sampling. The staged `SDV-NUI.exe` also found the patch by model name via MCP, ran a masked SDXL edit with a system-only PATH and preserved all unmasked pixels. The ZIP contains the tested worker JAR and inference DLL byte for byte. The user supplies the Fooocus weights separately.

The nine-channel `sd_xl_base_1.0_inpainting_0.1` checkpoint completed on Radeon 780M and preserved every pixel outside the mask. The patched mask region showed strong color artifacts in this seven-step run. The stock patch targets a four-channel input convolution, so the worker leaves the nine-channel input weight unchanged when its shape differs. Image quality for this combination remains unverified.

Each job wrote a 5,135,174,472-byte temporary U-Net. Both completed runs released that file. Early runs reached sampling but failed at cleanup on Windows while the native loader held a memory map. The current worker disables memory mapping for the scoped graph, unloads the temporary components and restores the usual setting when the job ends.

## Windows v0.45

The ZIP SHA-256 is `8afb4687c47c1b01ab53fcec7a8a2546d9cd286505e0faa41b84a17a3208c0fd`. The bundled MCP `img2img` tool processed a negative-weight term through NegPiP on Radeon 780M with SD1.5 at 512 × 512. The executable from a fresh ZIP extraction repeated the test on RTX 3090 with SDXL at 768 × 768. Both workers reported `cuda=false` with a system-only PATH.

## Windows v0.44

The ZIP SHA-256 is `cbe8d5908949acacca63ca626f9a40c39092938a40cc3ac8df7d3a616bfec17e`. The packaged MCP `img2img` tool ran FreeU inpainting with a PNG mask and zero mask blur. The staged executable ran SD1.5 at 512 × 512 on Radeon 780M. The executable from a fresh ZIP extraction ran SDXL at 768 × 768 on RTX 3090. Both kept every source pixel outside the mask, used a system-only PATH and reported `cuda=false`.

## Windows v0.43

The ZIP SHA-256 is `4e694e00d5ef40d1012839be265b6737e2907078eeb6926be02572c081b41b9d`. The packaged MCP `img2img` tool applied Latent Modifier sharpness, tone mapping, spectral clamp and seeded noise. The staged executable generated SD1.5 at 512 × 512 on Radeon 780M. The executable from a fresh ZIP extraction generated SDXL at 768 × 768 on RTX 3090. Both used the bundled Java 25 and Vulkan DLL with a system-only PATH and reported `cuda=false`.

## Windows v0.42

The ZIP SHA-256 is `41847f4897f95d97fa9dd6fd9eb3bc2cfae74ac7724c01919d92714134b8cecc`. The packaged executable ran MultiDiffusion through the MCP `img2img` tool with 320 × 320 tiles, 64 px overlap, and Gaussian blending. SD1.5 completed at 512 × 512 on Radeon 780M, and SDXL completed at 768 × 768 on RTX 3090 from a fresh ZIP extraction. Both runs used a system-only PATH and reported `cuda=false`.

## Windows v0.41

The ZIP SHA-256 is `e1facd1ce694e230076b37a1fcea8ed64bedc1197b92e507a23db757f670dc4c`. The Windows executable ran the Weight Gradient hook through the MCP `img2img` tool using the bundled Vulkan DLL and JDK 25 with a system-only PATH. The staged package completed an SD1.5 run on Radeon 780M at 512 × 512. The executable from a fresh ZIP extraction completed an SDXL run on RTX 3090 at 768 × 768. Both workers reported `cuda=false`.

## Windows v0.40

The ZIP SHA-256 is `e08c17493fe1be4a16b4b4f347889fcac30818c2abcc9f0c627064653c1027ef`. The executable ran Prompt Fusion through the MCP `img2img` tool using the bundled JDK 25 and Vulkan DLL with a system-only PATH. The staged package generated at 512 × 512 on Radeon 780M with SD1.5 and at 768 × 768 on RTX 3090 with SDXL. A fresh ZIP extraction repeated the SDXL test on RTX 3090. The worker reported a Vulkan device and `cuda=false` in all three runs.

## Windows v0.39

The ZIP SHA-256 is `6829b85761a96f35318f66999ebe6380bb0baa60cb0285e82541534b4f122a31`. Using the bundled JDK and Vulkan DLL over MCP, the executable exported an unpadded conditioning PT and read it back for img2img. That image matched a `?prompt(..., no_padding=True)` and identity `?eval` on both Radeon 780M with SD1.5 at 512 x 512 and RTX 3090 with SDXL at 768 x 768. A fresh extraction of the ZIP also passed the MCP replay with SD1.5 on RTX 3090.

The two unpadded SD1.5 CLIP output rows each reached cosine similarity above 0.99999 against an independent CPU Transformers run with the same checkpoint and two input tokens. Export-only options retained the original generation pixels in paired tests.

## Windows v0.38

The v0.38 package includes the patched Vulkan DLL, JVM script runtime and the optional WD, character search and BLIP base models. Its ZIP SHA-256 is `e412150bfe62ce744bf0874b87cd6c27a67366f9fa7b11687b89b7514586c217`.

The staged executable ran img2img on Radeon 780M with SD1.5 at 512 x 512 and SDXL at 768 x 768 using the bundled Vulkan DLL and JDK 25. The MCP worker advertised Dynamic Thresholding, Deep Shrink, Token Downsampling, SVD, Chara Searcher and NSFW Checker. A script executed on the bundled JVM and returned the expected result with a system-only PATH.

## GPU comparison using the same packaged EXE

SDV-NUI v0.37 ran a single img2img job on each adapter with the same input PNG, three Euler steps, Karras scheduling, and seed 12345. The host had other applications running. The measurements are single runs.

| Checkpoint and size | Radeon 780M generation | RTX 3090 generation | Radeon 780M end to end | RTX 3090 end to end |
| --- | ---: | ---: | ---: | ---: |
| animekawa_v10, 512 x 512 | 42.77 s | 3.72 s | 60.80 s | 10.16 s |
| animaPencilXL_v500, 768 x 768 | 75.40 s | 10.07 s | 100.26 s | 22.35 s |

End-to-end times include process startup, model selection, generation and shutdown of the MCP connection.

## v0.34 Vulkan port

The extracted `SDV-NUI.exe` completed real img2img jobs over MCP on the Radeon 780M with SD1.5 at 512 × 512 and SDXL at 768 × 768. Each run used the same PNG source, three Euler steps, Karras scheduling and seed 12345. End-to-end times including worker startup, checkpoint loading and output were 28 and 77 seconds. Both runs used a system-only PATH and the bundled Java and inference runtimes. The ZIP tested here had SHA-256 `ddd5b4df7d4244f623a2fc8176a77b36e111a890c1e40017ace7eb763fa1c52d`.

The 780M also produced a three-frame SD1.5 AnimateDiff sequence and a 512 × 512 SDXL PhotoMaker v1 image using one reference. The motion frames were visually distinct. A four-step PhotoMaker run produced a recognizable fox with color artifacts. These short runs exercise the model paths. They do not measure identity retention or image quality. GIF, WebP, MP4 and WebM exports completed. The SD1.5 quick system benchmark completed ten 256 × 256 steps in 12.2 seconds, and the VRAM calibration recorded all four requested cases.

See the [feature inventory](vulkan-parity.md) for tested combinations and outstanding work. Intel hardware has not been tested.

## Earlier txt2img package

The tested Windows x64 ZIP was 370,275,849 bytes. Its SHA-256 was `a5f3d81967b846ec6cbc960bb4fe1597a1a5c799dad5600660d160ac6d538eb1`. The extracted desktop JAR was `4bf4ad5909bf0d6d9b14103ccc73e155a10faec9c1c6e7ecabdbe22465347d79` and the worker JAR was `e32ae68ad604283b46c72f530554e585b7c8a56869c8b893209b61cdd9a8fa76`. Build instructions and supported controls are in [WINDOWS_VULKAN.md](WINDOWS_VULKAN.md).

| Route | Selected device | Checkpoint | Size | Observed result |
|---|---|---|---|---|
| Extracted desktop, real Generate action via `--autogen` | Radeon 780M | animekawa_v10, SD1.5 | 512 × 512 | PNG, gallery preview and correct device label. Eight Euler steps, Karras, seed 12345. |
| Java 25 FFM smoke | Radeon 780M | animaPencilXL_v500, SDXL | 768 × 768 | Eight steps. Sampling took 117.07 s, VAE decode 16.54 s. |
| Extracted executable, external MCP client over stdio | GeForce RTX 3090 | animaPencilXL_v500, SDXL | 768 × 768 | Model selection, status and txt2img completed. PNG metadata reported the selected adapter and 14.48 s generation time. |
| Fresh Windows Sandbox, extracted ZIP, desktop Generate | GeForce RTX 3090 through the guest Vulkan driver | animekawa_v10, SD1.5 | 512 × 512 | PNG contained the RTX adapter name. The guest used the bundled runtimes with networking disabled and no CUDA Toolkit. |

Each image was inspected visually. The prompt asks for a fox in a meadow. Images showed the subject and landscape on both adapters. At the same seed the desktop AMD SD1.5 image matched the direct FFM invocation pixel for pixel. Timing here describes individual runs and includes different phases as labeled. Intel hardware was unavailable.

The clean Windows guest initially had the Vulkan loader but lacked the VC++ and OpenMP runtime DLLs. The final ZIP includes the required redistributable files. The clean guest verified the ZIP hash, extracted it to its own local disk, and generated an image with its own settings directory. The host runs also used a process PATH restricted to Windows system directories. The Java worker loaded ggml-vulkan and vulkan-1. The 23 shipped inference/runtime DLLs had no CUDA, cuDNN, cuBLAS or Torch imports reported by `dumpbin /dependents`. The assembled desktop JAR had exactly one engine provider, `sdfx.engine.vulkan.VulkanBackendProvider`.

## Protocol and coverage

A native cancellation test interrupted a 12-step job at its first step and then generated another image using the same model context. The packaged MCP dry-run also generated an image on the JVM. A direct worker session loaded SD1.5, retained its model token after a missing checkpoint was requested, switched to SDXL with a new token, and unloaded it. The worker protocol tests covered malformed-request recovery, unknown-device diagnostics, explicit hook rejection and normal shutdown. A fresh Vulkan profile defaults the Model Keyword hook off. Saving the GPU setting preserves hidden settings shared with conventional packages.

The migrated generation path covers checkpoint selection, txt2img, sampler and scheduler selection, clip skip, progress, interruption, batch images, PNG output and MCP/desktop integration. The worker's `hello.features` is the source of engine capability discovery. The legacy worker's feature list and the extension ledger include img2img, conditioning, postprocessing, upscaling, model editing and numerous extension hooks. Backend support for these features remains separate migration work. Generic host-side tools can still appear in the UI and MCP tool catalog.

## JVM test results

The initial parallel aggregate exposed the dry-run launcher, Model Keyword default, and protocol-field regressions. Three model-card scanner assertions also failed during concurrent execution and the full catalog suite passed in isolation. After corrections, the Vulkan-focused suites passed (142 tests with one scala-torch-specific skip); that skipped case passed on the conventional build alongside eight legacy launch and dry-run tests. The FFM worker protocol suite passed four tests. A subsequent sequential sbt run of all seven Vulkan-profile modules exited successfully, with 265 cases executed successfully, 13 skipped and prior successful tests reused by sbt 2 testQuick.
