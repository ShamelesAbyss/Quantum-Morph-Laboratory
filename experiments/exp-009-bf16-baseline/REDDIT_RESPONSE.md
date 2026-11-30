Following up with the original-model baseline that was missing from EXP-008. I could not safely run BF16 inference for the original Qwen/Qwen2.5-Coder-14B-Instruct: its 29.54 GB checkpoint exceeded the 15.51 GB free RAM measured before runtime overhead. I therefore used a smaller, supported instruction model for a separate follow-up: **Qwen/Qwen2.5-3B-Instruct**, pinned to revision aa8e72537993ba99e69dfaafa59ed015b17504d1 (3,085,938,688 parameters). This is not a 14B result.

Both variants below used the exact two EXP-008 prompts, the same system prompt, byte-identical tokenizer and matching chat-template string, greedy decoding, temperature 0, seed 42, INT8 KV cache, CPU backend, 1,024-token context, and a **768-token output limit**. One generation was run per prompt per variant. All four generations reached EOS; none hit the cap.

**System prompt used verbatim:** `You are Qwen, created by Alibaba Cloud. You are a helpful assistant.`

## Comparison

| Variant | Full QMF size | Effective bits/parameter | Sampled process peak working set | Prompt A rate (tokens/s) | Prompt B rate (tokens/s) | Prompt A / B tokens | JSON-only result |
|---|---:|---:|---:|---:|---:|---:|---|
| 3B original BF16 | 6,172,432,824 B | 16.001440 | 6,248,873,984 B | 0.8804 | 0.2302 | 555 / 33 | Pass |
| 3B INT4_Q4_0 (symmetric, group 32) | 1,736,764,833 B | 4.502396 | 1,809,485,824 B | 0.1783 | 0.04882 | 531 / 33 | Pass |

Memory is a one-second sampled **process** working-set peak, not a system-wide peak. Rates are runtime-reported full generation-call rates, not a decode-only benchmark. INT4 was about 71.9% smaller than the BF16 QMF, but it was slower in these CPU runs on this machine. That is a measurement for this setup, not a general speed claim.

## Exact prompts

**Prompt A**

> I'm exhausted after working all day and only have eggs, rice, frozen vegetables, soy sauce, and butter at home. Suggest a simple dinner I can make in under 20 minutes. Explain how to make it in a friendly and practical way.

**Prompt B**

> Return only a valid JSON object containing exactly three keys in this order: title, items, and total. The title must be 'Shopping List'. The items must be an array containing exactly three strings: 'apples', 'rice', and 'milk', in that order. The total must be the integer 3. Do not include Markdown, code fences, explanations, or any additional text.

## Complete unedited BF16 responses

**Prompt A** (the outer four-backtick delimiters are display wrappers only):

``text
Sure, I'd be happy to help you whip up a quick and easy dinner using the ingredients you have on hand! Let's make a tasty and filling dish called "Stir-Fried Rice with Vegetables and Eggs."

### Ingredients:
- 1 cup of rice (cooked)
- 2 eggs
- 1 cup of frozen vegetables (such as peas, carrots, and corn)
- 1 tablespoon of soy sauce
- 1 tablespoon of butter
- Salt and pepper to taste

### Instructions:

1. **Prepare the Rice:**
   - If your rice is not already cooked, you can start by cooking it. If you're using a rice cooker, follow the instructions on the package. If you're cooking it by hand, use about 2 cups of water per cup of rice and cook until the water is absorbed and the rice is tender.

2. **Cook the Eggs:**
   - Crack the eggs into a bowl and beat them lightly. Heat a tablespoon of butter in a pan over medium heat. Once the butter is melted and the pan is hot, pour in the beaten eggs.
   - Let the eggs cook for about 1-2 minutes, stirring occasionally, until they start to set. Then, use a spatula to break the eggs into small pieces and cook for another 1-2 minutes until fully cooked. Remove from heat and set aside.

3. **Cook the Vegetables:**
   - While the eggs are cooking, heat another tablespoon of butter in the same pan over medium heat. Add the frozen vegetables and stir them around to coat with the butter.
   - Cook the vegetables for about 3-4 minutes, stirring occasionally, until they are just tender but still have a slight crunch. Season with a little salt and pepper.

4. **Combine Everything:**
   - Once the rice is cooked and the vegetables are ready, add the cooked rice to the pan with the vegetables and eggs.
   - Stir everything together to combine. Add the soy sauce and mix well to coat the rice and vegetables evenly.

5. **Serve:**
   - Serve the stir-fried rice with vegetables and eggs hot. You can garnish with a sprinkle of chopped green onions or sesame seeds if you have them.

### Tips:
- If you don't have frozen vegetables, you can use fresh ones like broccoli florets, bell peppers, or snap peas. Just make sure to cook them briefly to retain their crunch.
- Feel free to add other ingredients like sliced mushrooms or tofu if you have them and want to make it a bit more substantial.
- This dish is very customizable. Feel free to adjust the amount of soy sauce and seasonings to your taste.

Enjoy your quick and satisfying dinner!
``

**Prompt B**:

``text
{
  "title": "Shopping List",
  "items": ["apples", "rice", "milk"],
  "total": 3
}
``

## Complete unedited INT4 responses

**Prompt A** (the outer four-backtick delimiters are display wrappers only):

``text
Sure, I'll guide you through a quick and easy dinner using the ingredients you have. Let's make a delicious and nutritious dish called "Quick Rice and Vegetable Stir-Fry."

### Ingredients:
- 1 cup of rice (you can use cooked rice if you have some)
- 1 cup of frozen vegetables (such as peas, carrots, and corn)
- 1 tablespoon of soy sauce
- 1 tablespoon of butter
- 1 tablespoon of oil (for cooking)
- Salt and pepper to taste
- Optional: 1 small onion, sliced (for extra flavor)

### Instructions:

1. **Prepare the Rice:**
   - If you have frozen rice, you can skip this step. If you have cooked rice, you can use that too.
   - If you're using frozen rice, make sure to thaw it if it's frozen. If you're using cooked rice, just set it aside to cool a bit.

2. **Cook the Rice:**
   - If you're using frozen rice, cook it according to the package instructions. If you're using cooked rice, just set it aside to cool a bit.

3. **Prepare the Vegetables:**
   - Thaw the frozen vegetables if necessary. If you're using frozen vegetables, you can skip this step.

4. **Cook the Vegetables:**
   - In a large skillet or wok, heat the butter and oil over medium-high heat.
   - Add the sliced onions (if using) and cook for about 2 minutes until they start to soften.
   - Add the frozen vegetables and cook for another 3-5 minutes until they are just tender.

5. **Combine Rice and Vegetables:**
   - Once the vegetables are cooked, add the cooked rice to the skillet.
   - Stir everything together for about 2 minutes to combine the flavors.

6. **Season:**
   - Add the soy sauce and mix well. Adjust the seasoning with salt and pepper to taste.

7. **Serve:**
   - Serve the stir-fry hot, garnished with a sprinkle of chopped green onions or sesame seeds if you have them.

### Tips:
- If you don’t have a wok, a large skillet will work just fine.
- You can add other vegetables like bell peppers or mushrooms if you have them.
- If you don’t have butter, you can use olive oil or another neutral-flavored oil.

This dish is not only quick but also nutritious, providing a good mix of carbohydrates from the rice and vegetables. Enjoy your meal, and take a moment to relax after your hard work!
``

**Prompt B**:

``text
{
  "title": "Shopping List",
  "items": ["apples", "rice", "milk"],
  "total": 3
}
``

## What the comparison does and does not show

The 3B BF16 answer to Prompt B was **not fenced**: it is a valid standalone JSON object with exactly the requested keys, in the requested order, and exact values. INT4 produced the same unfenced JSON and also passed. Thus the fence seen in all three 14B compressed EXP-008 outputs did not appear in either of these 3B runs. **We still do not know whether the original 14B BF16 model would fence the JSON**, because that checkpoint could not be safely run; a 3B result cannot answer for the distinct 14B model.

For Prompt A, both variants are friendly and plausible, but both make assumptions beyond the listed supplies and do not establish a reliable under-20-minute total if rice must be cooked from scratch. The INT4 sample additionally suggests oil/onion and contains confusing repeated directions about “frozen rice”; those differences are visible in this single INT4-vs-BF16 comparison, but one greedy run per condition cannot prove compression caused them. Shared shortcomings also appear in BF16, so they are not newly attributable to compression here.

Only INT4 completed the calibrated compression ladder. INT3, INT2, QMR-200, QMR-175, and QMR-150 were **skipped before compression** because free RAM fell below the controller's 21 GiB safety threshold. No results are claimed for those tiers. EXP-008 remains separate: it used the 14B Coder checkpoint, WGPU/Vulkan, and a 384-token output cap. The Qwen Research License is non-commercial unless separately licensed.

Evidence:
- EXP-009 report: https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/blob/main/docs/EXP-009_ORIGINAL_MODEL_BASELINE.md
- Machine-readable results: https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/blob/main/experiments/exp-009-bf16-baseline/results/results.json
- Complete BF16 raw result (including token IDs and timing): https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/blob/main/experiments/exp-009-bf16-baseline/results/response-bf16-run01.json
- Complete INT4 raw result (including token IDs and timing): https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/blob/main/experiments/exp-009-bf16-baseline/results/response-int4-run01.json
- Tier attempts and measured resource skips: https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/blob/main/experiments/exp-009-bf16-baseline/results/compression-tier-manifest.json
- EXP-008 report and unchanged raw comparison: https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/blob/main/docs/REAL_WORLD_COMPRESSION_PROMPT_EXPERIMENT.md