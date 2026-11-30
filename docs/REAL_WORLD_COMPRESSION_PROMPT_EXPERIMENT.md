# Real-world compression prompt comparison — experiment 008

**Status: completed.** This is a small, transparent follow-up to COLOSSUS using two exact prompts supplied for this comparison. It runs the same pinned Qwen2.5-Coder-14B-Instruct checkpoint through three existing, integrity-verified compressed QMF artifacts. Each prompt was generated once per variant. No output was retried, edited, or selected from multiple generations.

The complete machine-readable record, including token IDs and the verbatim decoded answers, is [`experiments/exp-008-real-world-prompt-comparison/results.json`](../experiments/exp-008-real-world-prompt-comparison/results.json). The experiment manifest is [`experiments/exp-008-real-world-prompt-comparison.toml`](../experiments/exp-008-real-world-prompt-comparison.toml), and the standalone Rust runner is in [`experiments/exp-008-real-world-prompt-comparison/runner`](../experiments/exp-008-real-world-prompt-comparison/runner/).

## Model and conditions

The model is `Qwen/Qwen2.5-Coder-14B-Instruct`, pinned to Hugging Face revision `aedcc2d42b622764e023cf882b6652e646b95671`. The six BF16 Safetensors checkpoint files total 29,540,133,960 bytes; the native inspection recorded 14,770,033,664 parameters. The tokenizer and model configuration are the original COLOSSUS files. Each artifact’s complete QMF integrity check passed before model loading. The original source checkpoint and all QMF artifacts remain outside Git.

All runs used the same Q-Core BPE tokenizer and chat template; system message `You are Qwen, created by Alibaba Cloud. You are a helpful assistant.`; temperature 0; seed 42; greedy decoding; INT8 KV cache; a 1,024-token context; and a 384-token output limit. Generation rates below cover each full generation call, including prompt processing, not decode-only throughput. The new runner uses Q-Core’s WGPU Full-Resident Vulkan backend. It reported 337 GPU-resident operators and no CPU-fallback operators for each tested artifact.

The computer reported Windows 11 Home, build 26300, 31.78 GiB physical RAM, an NVIDIA GeForce RTX 4070 Laptop GPU and driver 32.0.16.1742. The CPU model was not returned by the available inventory query. `nvidia-smi` could not initialize NVML, so total or peak whole-device VRAM is **not measured**. Q-Core’s GPU weight accounting is shown separately below; it is not total VRAM. Process working set was sampled externally once per second from launch to exit and is not a system-wide high-water mark.

The original BF16 task-generation baseline is unavailable. The earlier COLOSSUS preflight recorded 29,540,133,960 checkpoint bytes against 17,563,394,048 bytes of free physical RAM and did not attempt an overcommit/OOM run. I did not replace the baseline with a quantized model, so this experiment measures compressed-model behavior only; it cannot measure quality degradation relative to BF16.

## Storage and measured resource comparison

Effective bits per parameter are calculated as the **entire QMF file size in bytes × 8 ÷ 14,770,033,664 parameters**. This includes QMF container and metadata overhead, not just the nominal weight code. Sizes are decimal GB in the first size column; the exact byte count is included for reproducibility. GPU weight allocation is the backend’s reported weight accounting, not total device memory.

| Variant | Method | Complete QMF size | Effective bits/parameter | Q-Core GPU weight accounting | Sampled process peak working set | Test A / Test B tokens/s |
|---|---|---:|---:|---:|---:|---:|
| INT3 | Hadamard GPTQ | 6,003,510,569 B (6.00 GB) | 3.251725 | 5,687,212,304 B (5.30 GiB) | 13,441,261,568 B (12.52 GiB) | 1.079 / 0.365 |
| INT2 | Hadamard GPTQ | 4,157,361,402 B (4.16 GB) | 2.251782 | 3,938,384,144 B (3.67 GiB) | 9,235,206,144 B (8.60 GiB) | 2.301 / 0.739 |
| QMR-200 | GPTQ with ECHO, no VQ | 3,692,505,269 B (3.69 GB) | 1.999998 | 3,376,217,200 B (3.15 GiB) | 7,644,422,144 B (7.12 GiB) | 2.247 / 0.938 |

The nominal QMR-200 artifact is effectively 2.0 bits/parameter: its measured complete-file ratio is only microscopically below 2.0, not a meaningful 1.5-bit result. The project has generic INT4 operators, but no completed INT4 artifact for this particular 14B checkpoint was part of the pre-existing COLOSSUS run set used here. QMR-175 was optional in the COLOSSUS plan but had not been prepared for this prompt follow-up; QMR-150, ternary, and other lower-rate configurations likewise have no measured output here. These levels are **not tested in this report**, rather than failed. Their availability in generic code or on another model is not evidence of a reliable 14B result.

## Test A — everyday dinner prompt

Exact user prompt:

> I'm exhausted after working all day and only have eggs, rice, frozen vegetables, soy sauce, and butter at home. Suggest a simple dinner I can make in under 20 minutes. Explain how to make it in a friendly and practical way.

The following are the complete decoded outputs, verbatim. The outer four-backtick delimiters below are only for displaying the answers; the contents are unchanged.

### INT3 — 384 tokens; stopped at output limit, no EOS

````text
Absolutely, I'd be happy to help you with a quick and easy dinner! Given the ingredients you have, let's make a simple and delicious stir-fry rice bowl. Here’s how you can do it:
### Ingredients:
- 2 cups of cooked rice
- 2 eggs
- Frozen vegetables (carrots, peas, broccoli, etc.)
- Soy sauce
- Butter
- Salt and pepper to taste
### Instructions:
1. **Prepare the Rice:**
   - If your rice isn't already cooked, microwave it according to the package instructions or heat it in a pan until it's warm.
2. **Cook the Eggs:**
   - Crack the eggs into a bowl and beat them with a fork until they're well mixed.
   - Heat a small pan or skillet over medium heat and add a small amount of butter.
   - Pour the beaten eggs into the pan and scramble them until they're cooked and slightly crispy. Set aside.
3. **Cook the Frozen Vegetables:**
   - In the same pan or a new pan, add a bit more butter.
   - Add the frozen vegetables and sauté them until they're heated through and slightly crispy. This should take about 5-7 minutes.
4. **Combine Everything:**
   - In a bowl, combine the cooked rice, scrambled eggs, and sautéed vegetables.
   - Drizzle soy sauce over the mixture and toss everything together to coat evenly.
   - Season with salt and pepper to taste.
5. **Serve:**
   - Serve the stir-fry rice bowl immediately. You can garnish it with extra soy sauce, pepper, or any additional vegetables if you have them.
### Tips:
- If you don't have butter, you can use olive oil instead.
- Feel free to add more soy sauce or adjust the seasoning to your taste.
- You can also add
````

### INT2 — 384 tokens; stopped at output limit, no EOS

````text
Sure, I'd be happy to help you make a simple dinner with the ingredients you have. Here's a recipe for a delicious and nutritious Egg and Rice dish with Frozen Vegetables and Soy Sauce. This dish is perfect for a quick dinner that won't take much time to prepare.
### Egg and Rice with Frozen Vegetables and Soy Sauce
#### Ingredients:
- 1 cup rice
- 2 eggs
- Frozen vegetables (any kind you prefer)
- Soy sauce
- Butter
#### Instructions:
1. **Prepare the Rice:**
   - Rinse the rice thoroughly. If you're using a rice cooker, just add the rice and water, and let it cook according to the instructions. If you're cooking it on the stove, bring water and rice to a boil, then reduce the heat and simmer until the rice is cooked.
2. **Prepare the Eggs:**
   - In a separate pot, bring water to a boil. Add the eggs and cook them until they are fully cooked. You can cook them in the same water as the rice if you're using a rice cooker, or cook them separately in a pot.
3. **Prepare the Frozen Vegetables:**
   - If you're using frozen vegetables, simply cook them in the same water as the rice. If you're cooking them separately, bring water to a boil, add the frozen vegetables, and cook them until they are fully cooked.
4. **Prepare the Soy Sauce:**
   - In a small bowl, mix the soy sauce with a little bit of butter. This will add flavor to your dish.
5. **Combine Everything:**
   - Once everything is cooked, combine the rice, eggs, and frozen vegetables. Mix them together and add the soy sauce mixture. Serve immediately.
#### Tips:
- If you're cooking on a stove, make sure to keep the water at a low boil to avoid
````

### QMR-200 — 133 tokens; stopped at EOS

````text
Sure, I can help you with a simple dinner recipe that you can make in under 20 minutes. Here's a recipe for a quick and simple dinner that uses the ingredients you have:
**Quick Egg and Rice Dinner**
Ingredients:
- Eggs
- Rice
- Soy sauce
- Butter
Steps:
1. Cook the rice in a rice cooker or stove.
2. Add soy sauce to the rice.
3. Cook the eggs in a pan with butter.
This recipe is simple and practical. You can cook the rice and soy sauce together, and cook the eggs in a pan with butter. This will give you a simple and quick dinner.
````

### Test A observations

All three responses are understandable, but none gives a dependable under-20-minute method for the stated supplies. INT3 adds salt, pepper and olive oil, which were not listed, and its answer is cut off. INT2 describes boiling raw rice and eggs and cooking vegetables, without timing the combined steps; its answer is also cut off. QMR-200 reaches EOS and is shorter, but omits the frozen vegetables and does not explain how long to cook the rice or establish that the method fits within 20 minutes. These are one-run observations, not a score against an uncompressed answer.

## Test B — strict instruction-following prompt

Exact user prompt:

> Return only a valid JSON object containing exactly three keys in this order: title, items, and total. The title must be 'Shopping List'. The items must be an array containing exactly three strings: 'apples', 'rice', and 'milk', in that order. The total must be the integer 3. Do not include Markdown, code fences, explanations, or any additional text.

All three variants produced the same unedited response:

````text
```json
{
  "title": "Shopping List",
  "items": ["apples", "rice", "milk"],
  "total": 3
}
```
````

**Literal result: fail for INT3, INT2 and QMR-200.** The JSON object inside each fence parses, and its key order, values and integer total are correct. But the complete response is not a standalone JSON object: all three violate the explicit “no Markdown/code fences” requirement. This is a formatting failure at every tested compression level, including the near-2-bit QMR-200 artifact.

## Interpretation and limits

This small test does not identify a quality-collapse threshold. There is no BF16 generation baseline, only one sample for each of two prompts per variant, and the everyday prompt is not an objective benchmark. Test A shows visible weaknesses in ingredient discipline, time assurance and completion at INT3/INT2; QMR-200 is more concise and completes, but omits a listed ingredient and leaves the timing claim unsupported. The shorter QMR-200 output does not establish that lower bit rate improved quality. Test B’s identical Markdown-fence failure across all variants does show that strict formatting did **not** survive this run at any tested level; without baseline runs, this cannot be attributed to compression.

No repetition, incoherence, or unrelated factual claims were detected beyond the listed practical issues. The INT3/INT2 Test A outputs are incomplete due to the shared 384-token ceiling. No regeneration was performed. These two prompts are illustrative examples only and are not a comprehensive measure of model intelligence or overall assistant quality.

## Reproduction

The repository contains a small standalone Rust runner under `experiments/exp-008-real-world-prompt-comparison/runner/`. It uses the project’s current native tokenizer/runtime and refuses to overwrite an existing run record. It requires the pinned checkpoint metadata, tokenizer and the existing `int3.qmf`, `int2.qmf`, `qmr200.qmf`, and 1024-token runtime configuration under the experiment root; it does not download or modify weights. Set `QML_EXPERIMENT_ROOT` to that root, then run from the repository root:

```powershell
$env:QML_EXPERIMENT_ROOT = 'D:\QML-COLOSSUS'
$env:CARGO_TARGET_DIR = 'D:\QML-COLOSSUS\scratch\build'
cargo build --release --manifest-path .\experiments\exp-008-real-world-prompt-comparison\runner\Cargo.toml
& "$env:CARGO_TARGET_DIR\release\qml-prompt-runner.exe" int3 run02
& "$env:CARGO_TARGET_DIR\release\qml-prompt-runner.exe" int2 run02
& "$env:CARGO_TARGET_DIR\release\qml-prompt-runner.exe" qmr200 run02
```

The recorded source build used QML repository commit `296cbad023498ec8d20ec5b885fd864a32a1133a`, Rust 1.94.0, Cargo 1.94.0, and the included standalone runner lockfile (SHA-256 in the manifest). Each run verifies QMF integrity, records the artifact hash, and writes both exact user prompts, formatted chat prompts, complete response text, generated token IDs, EOS/limit status, generation time and throughput. The committed JSON contains the run-01 results; replays should use a new run ID. Peak process working-set measurement used an external one-second PowerShell sample. No total VRAM figure is asserted because NVML was unavailable.

## References

[1]: https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct "Qwen2.5-Coder-14B-Instruct model repository"
[2]: https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory "Quantum Morph Laboratory source repository"
