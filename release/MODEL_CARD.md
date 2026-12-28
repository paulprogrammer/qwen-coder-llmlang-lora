---
base_model: Qwen/Qwen2.5-Coder-7B-Instruct
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
tags: [lora, code, llmlang]
datasets: [aviancer/llmlang-instruct]
---

# Qwen2.5-Coder 7B LoRA for llmlang

Code models do not know [llmlang](https://github.com/paulprogrammer/llmlang), a statically typed, prefix-arity language compiled with LLVM. Untrained Qwen2.5-Coder 7B solves none of our tasks from memory. This LoRA adapter teaches it the language, so prompts do not need the specification.

## Results

Percent of tasks where the first answer compiles and passes hidden tests, with no specification in the prompt:

| | 55 functions | 30 programs | 36 sealed functions |
|---|---|---|---|
| Untrained 7B | 0 | 0 | 0 |
| This adapter (seed 3407) | 69 | 40 | 42 |
| Same recipe, seed 1 | 56 | 40 | 42 |
| Same recipe, seed 2 | 53 | 40 | 36 |

This adapter had the luckiest seed on the first set. Judge the recipe by the average of the three (59, 40, 40).

All scores come from the Q4_K_M GGUF in this repository, served by llama.cpp. The adapter on the unquantized base model has not been benchmarked.

## Files

- `adapter_model.safetensors`: the adapter, rank 32
- `qwen7b-lora-v3.Q4_K_M.gguf`: the merged model, ready for llama.cpp
- `seed-1/`, `seed-2/`: adapters from the two repeat runs

## Use

Use the system prompt from training, word for word:

```
You are an expert programmer writing llmlang, a statically typed, prefix-arity language compiled with LLVM. Source files use the .llm extension.
```

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Qwen/Qwen2.5-Coder-7B-Instruct"
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, dtype="auto", device_map="auto"), "aviancer/qwen2.5-coder-7b-llmlang-lora")
tokenizer = AutoTokenizer.from_pretrained(base)
```

## Limits

- More than half of the sealed tasks fail. Compile and test everything it writes.
- It was trained and tested on single functions and small programs only.
- Known weak spots: dividing money by a plain integer, CSV handling, and invented standard library functions.
- It targets llmlang at commit `9710ed9`. Later syntax changes will not be reflected.

## Training

4-bit QLoRA, two epochs, 2,736 examples. The code, benchmark, and full history are at [qwen-coder-llmlang-lora](https://github.com/paulprogrammer/qwen-coder-llmlang-lora), and the data is at [aviancer/llmlang-instruct](https://huggingface.co/datasets/aviancer/llmlang-instruct).

## License

Apache 2.0, as for the base model. The training data includes material under other terms, described in its dataset card.
