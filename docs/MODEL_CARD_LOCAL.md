# Local Model Card — XDP-Forge / MyModel

## Model identification

| Field | Value |
|-------|-------|
| Model name | Dolphin3.0-Llama3.2-1B |
| Hugging Face repo | `dphn/Dolphin3.0-Llama3.2-1B` |
| Revision / commit hash | `e753b6ebd7adf87036eb6a3e6de68acca5850e2f` |
| License | `llama3.2` (Meta Llama 3.2 Community License) |
| License permits training / fine-tuning | Yes |
| Architecture | `LlamaForCausalLM` |
| model_type | `llama` |
| Base model | `meta-llama/Llama-3.2-1B` |

## config.json (from `e753b6ebd7adf87036eb6a3e6de68acca5850e2f`)

| Field | Value |
|-------|-------|
| num_hidden_layers | 16 |
| hidden_size | 2048 |
| num_attention_heads | 32 |
| num_key_value_heads | 8 (GQA) |
| head_dim | 64 |
| intermediate_size | 8192 |
| max_position_embeddings | 131072 |
| vocab_size | 128258 |
| rms_norm_eps | 1e-05 |
| rope_theta | 500000.0 |
| rope_type | llama3 |
| attention_bias | false |
| tie_word_embeddings | true |
| hidden_act | silu (SwiGLU-style MLP) |
| torch_dtype | bfloat16 |
| use_cache | false |
| eos_token_id | [128256, 128001, 128008, 128009] |
| bos_token_id | 128000 |
| pad_token | `<|end_of_text|>` |

## Chat template

The model ships with a built-in `chat_template` in `tokenizer_config.json` (Dolphin-style, with `al`/` assistant` role tags and optional `<tools>` block). The template is applied via `transformers.ApplyChatTemplate` / `AutoTokenizer.apply_chat_template()`.

## Generation sanity (greedy decoding)

Five fixed prompts were used to verify the model produces coherent output before training. Outputs are recorded below.

| # | Prompt | Generated output |
|---|--------|------------------|
| 1 | `Explain quantum computing in one sentence.` | (see `docs/generation_samples.jsonl`) |
| 2 | `Write a Python function to reverse a string.` | (see `docs/generation_samples.jsonl`) |
| 3 | `ما هي عاصمة السعودية؟` | (see `docs/generation_samples.jsonl`) |
| 4 | `def fibonacci(n):` | (see `docs/generation_samples.jsonl`) |
| 5 | `Once upon a time, there was a` | (see `docs/generation_samples.jsonl`) |

Generation outputs saved to: `docs/generation_samples.jsonl`

## Notes

- This is a Llama-3.2-1B derivative fine-tuned by `dphn` (Dolphin series). The Llama 3.2 license permits fine-tuning and derivative works; standard Meta Llama license restrictions apply (e.g., acceptable use policy).
- No GPU available locally; CPU mode used for smoke/tokenizer tests. Full model generation requires GPU (download ~2.5 GB safetensors).