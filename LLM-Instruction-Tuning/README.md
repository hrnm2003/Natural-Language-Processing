# LLM Instruction Following and Fine-Tuning Project

This project demonstrates a supervised fine-tuning (SFT) workflow for an instruction-following causal language model using **Parameter-Efficient Fine-Tuning (PEFT) with LoRA**. It uses **TinyLlama/TinyLlama-1.1B-Chat-v1.0** as the base model, prepares a subset of the Tulu 3 instruction-following dataset, trains LoRA adapters, merges the trained adapters into the base model, and evaluates instruction-following behavior with qualitative examples and the **IFEval** benchmark.

The notebook also compares four tokenizers on one English sample and one Persian sample, and estimates model-weight storage requirements for FP32, FP16, and BF16.

> **Scope note:** TinyLlama is the model fine-tuned in this project. Gemma 2, Gemma 3, and Llama 3.1 are used only in the tokenizer comparison; they are not fine-tuned in this notebook. The implementation uses LoRA, not QLoRA or 4-bit quantization.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Repository Contents and Generated Artifacts](#repository-contents-and-generated-artifacts)
3. [Dataset](#dataset)
4. [Tokenizer Comparison](#tokenizer-comparison)
5. [Base Model, Chat Template, and Precision](#base-model-chat-template-and-precision)
6. [Data Preparation](#data-preparation)
7. [LoRA Configuration](#lora-configuration)
8. [Training Configuration and Artifacts](#training-configuration-and-artifacts)
9. [Evaluation](#evaluation)
10. [Installation and Setup](#installation-and-setup)
11. [Running the Notebook](#running-the-notebook)
12. [Reproducibility Notes and Recommended Notebook Fixes](#reproducibility-notes-and-recommended-notebook-fixes)
13. [Known Limitations and Future Improvements](#known-limitations-and-future-improvements)
14. [References](#references)

---

## Project Overview

The project is organized as a notebook-based workflow with the following stages:

1. Load the instruction-following dataset and inspect its structure.
2. Compare the tokenization of English and Persian text across four model tokenizers.
3. Load TinyLlama and estimate model-weight memory requirements at different numerical precisions.
4. Format the selected conversations with the TinyLlama chat template and tokenize them.
5. Configure LoRA adapters and train them using the Hugging Face `Trainer` API.
6. Save the adapter checkpoint and merge the adapter weights into the base model.
7. Compare Base and Fine-Tuned outputs on five qualitative prompts.
8. Run IFEval with `lm-evaluation-harness` and inspect the benchmark results.

The main implementation is contained in `LLM_SFT_LORA_Evaluation.ipynb`.

## Repository Contents and Generated Artifacts

The project files covered by this documentation are:

```text
LLM-Instruction-Tuning/
├── LLM_SFT_LORA_Evaluation.ipynb
├── README.md
└── requirements.txt
```

The notebook creates the following directories and log files when the relevant cells are run:

| Path | Purpose |
|---|---|
| `tinyllama-sft/` | Trainer output directory and training checkpoints |
| `tinyllama-finetuned/` | Saved PEFT/LoRA adapter checkpoint |
| `tinyllama-merged/` | Base model with the trained LoRA adapter merged into it |
| `lm_eval_outputs_base/` | IFEval output for the base TinyLlama model |
| `lm_eval_outputs_merged/` | IFEval output for the merged fine-tuned model |
| `evaluation_logs_base.txt` | Console log from base-model evaluation |
| `evaluation_logs_merged.txt` | Console log from merged-model evaluation |

These are runtime-generated artifacts; their presence in the Git repository is not assumed.

---

## Dataset

**Dataset:** [`allenai/tulu-3-sft-personas-instruction-following`](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following)

The notebook loads the `train` split. The recorded dataset output reports **29,980 records** and the following fields:

| Field | Description |
|---|---|
| `id` | Example identifier |
| `prompt` | User instruction or prompt |
| `messages` | Conversation messages containing `role` and `content` |
| `constraints` | Instruction-following constraints associated with the example |

The notebook selects **the first 2,000 records** using `dataset.select(range(2000))`:

```python
sample_size = 2000
dataset = load_dataset(dataset_name, split="train")
selected_dataset = dataset.select(range(sample_size))
```

This is a sequential selection, not a random sample. The notebook does not shuffle the dataset before selecting these records, and it does not create a separate validation split.

---

## Tokenizer Comparison

The notebook compares four tokenizers:

1. `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
2. `google/gemma-2-2b-it`
3. `google/gemma-3-4b-it`
4. `meta-llama/Llama-3.1-8B`

Two samples are tokenized without adding special tokens:

- An English sample containing capitalization, symbols, whitespace, code-like fragments, and a mathematical expression.
- One Persian sentence.

The saved notebook output contains the following token counts:

| Tokenizer | English sample | Persian sample |
|---|---:|---:|
| TinyLlama 1.1B | 53 | 105 |
| Gemma 2 2B | 44 | 29 |
| Gemma 3 4B | 44 | 29 |
| Llama 3.1 8B | 40 | 31 |

### Interpretation

For the particular Persian sentence used in this notebook, Gemma 2 and Gemma 3 produce the smallest token count (29), followed by Llama 3.1 (31) and TinyLlama (105). For the English sample, Llama 3.1 produces the smallest token count (40).

These are observations about **token counts for the two selected samples only**. They do not demonstrate that one model understands Persian better, generates more accurate Persian, or performs better on a broader Persian-language benchmark. A wider evaluation using many representative samples would be needed for those conclusions.

Token boundaries can differ because tokenizers are trained with different vocabularies, algorithms, normalization rules, and training corpora. The notebook visualizes the decoded token pieces; it does not independently identify or benchmark each tokenizer's underlying algorithm or training data.

---

## Base Model, Chat Template, and Precision

### Fine-Tuning Base Model

The model used for SFT is:

[`TinyLlama/TinyLlama-1.1B-Chat-v1.0`](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)

The notebook reports **1,104,553,984 total parameters** (approximately 1.1 billion).

The other models in the tokenizer comparison are not used for SFT in this project.

### Chat Template

The notebook formats role-based messages with the TinyLlama tokenizer's native chat template using `tokenizer.apply_chat_template(...)`.

The saved example demonstrates role markers such as:

```text
<|system|>
You are chatbot assistant in law.</s>
<|user|>
Hello, how are you?</s>
```

The exact special-token format is model-specific. Using the tokenizer's chat template keeps the message structure consistent with the format expected by the selected chat model.

### Model-Weight Memory Estimate

The notebook loads the TinyLlama checkpoint with three data types and calculates the theoretical storage required for model parameters:

| Data type | Bytes per parameter | Estimated model-weight storage |
|---|---:|---:|
| FP32 (`torch.float32`) | 4 | ~4.10 GiB |
| FP16 (`torch.float16`) | 2 | ~2.05 GiB |
| BF16 (`torch.bfloat16`) | 2 | ~2.05 GiB |

These figures are **theoretical model-weight storage estimates**, calculated from the number of parameters and bytes per parameter. They are not measurements of peak GPU VRAM usage. They exclude additional memory for activations, gradients, optimizer states, temporary tensors, CUDA context, and other runtime overhead.

BF16 and FP16 have the same nominal storage size, but hardware support and numerical behavior differ. The notebook uses FP16 for the actual fine-tuning run; BF16 is included in the memory-estimation comparison.

---

## Data Preparation

The notebook applies the TinyLlama chat template to the `messages` field and tokenizes the formatted conversations.

The main settings are:

| Setting | Value |
|---|---:|
| Maximum sequence length | `1024` tokens |
| Truncation | Enabled |
| Padding | `max_length` |
| Chat template | TinyLlama tokenizer template |

The relevant implementation is equivalent to:

```python
MAX_SEQ_LENGTH = 1024


def tokenize_function(examples):
    formatted_text = tokenizer.apply_chat_template(
        examples["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return tokenizer(
        formatted_text,
        truncation=True,
        padding="max_length",
        max_length=MAX_SEQ_LENGTH,
    )

processed_dataset = selected_dataset.map(
    tokenize_function,
    batched=True,
)
```

The current notebook uses `DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)`. With this causal-language-modeling collator, labels are derived from the input token sequence and padding positions are ignored. The notebook does **not** implement assistant-only loss masking; consequently, the training objective is not restricted to Assistant response tokens alone.

---

## LoRA Configuration

The project uses **LoRA (Low-Rank Adaptation)** through the PEFT library. The base model weights are not fully fine-tuned; trainable low-rank adapter parameters are added to selected attention projection modules.

The configuration in the notebook is:

| Parameter | Value |
|---|---|
| `r` | `16` |
| `lora_alpha` | `32` |
| `lora_dropout` | `0.05` |
| `bias` | `none` |
| `task_type` | `CAUSAL_LM` |
| `target_modules` | `q_proj`, `v_proj`, `k_proj`, `o_proj` |

The saved PEFT output reports:

| Parameter count | Value |
|---|---:|
| Total parameters | 1,104,553,984 |
| Trainable parameters | 4,505,600 |
| Trainable proportion | 0.4079% (approximately 0.41%) |

The notebook uses `r=16` and `lora_alpha=32` as its selected configuration. These values should be understood as experimental hyperparameters, not as a demonstrated optimum. No hyperparameter sweep or validation-set comparison is included to establish that these values prevent overfitting or outperform alternative LoRA configurations.

---

## Training Configuration and Artifacts

The notebook uses the Hugging Face `Trainer` with the following configuration:

| Training argument | Value |
|---|---:|
| Epochs | 5 |
| Per-device train batch size | 4 |
| Gradient accumulation steps | 4 |
| Learning rate | `2e-4` |
| Weight decay | `0.01` |
| Optimizer | `adamw_torch` |
| Precision | FP16 |
| Logging interval | Every 50 steps |
| Checkpoint saving | Every epoch |
| Evaluation during training | Disabled (`eval_strategy="no"`) |
| Reporting integrations | Disabled (`report_to="none"`) |

The recorded training output shows **625 steps**, completion of **5 epochs**, and a runtime of approximately **1 hour, 3 minutes** in the environment where that notebook output was generated. Runtime depends on the hardware and software environment and should not be treated as a general performance guarantee.

### Saved Artifacts

The notebook saves the PEFT adapter and merged model to:

```text
./tinyllama-finetuned/
./tinyllama-merged/
```

The recorded output reports the following approximate sizes:

| Artifact | Reported size |
|---|---:|
| LoRA adapter checkpoint | 21.15 MiB |
| Merged model checkpoint | 2.05 GiB |

The adapter checkpoint contains the trained adapter weights. The merged checkpoint contains the base model with the trained LoRA updates integrated. A merged checkpoint can be loaded for inference without separately attaching the adapter.

---

## Evaluation

The notebook includes qualitative generation examples and quantitative evaluation with IFEval through [`lm-evaluation-harness`](https://github.com/EleutherAI/lm-evaluation-harness).

### Qualitative Evaluation

Five prompts are used to compare the Base and Fine-Tuned models. Each prompt adds constraints progressively:

1. Generate a slogan for a vintage blues record collection app.
2. Generate the slogan in uppercase.
3. Generate the slogan in uppercase and end with the word `soul`.
4. Also require exactly seven words.
5. Also require the entire answer to be in JSON format.

The saved outputs show that the Fine-Tuned model does not consistently satisfy all requested constraints. For example:

- Some outputs include additional explanatory text after the requested slogan.
- The response to the prompt requiring the final word `soul` does not end with that word.
- The response requiring exactly seven words does not consistently satisfy the word-count constraint.
- The final response contains multiple JSON-like fragments rather than one valid JSON object satisfying the complete instruction.

The Base model also fails several of the increasingly restrictive prompts. These five examples are qualitative illustrations, not a statistically representative evaluation. They do not support a claim that the Fine-Tuned model strictly follows every constraint.

**Inference implementation note:** The current notebook decodes `outputs[0]`, which includes the input prompt tokens as well as newly generated tokens. Its subsequent string split does not reliably remove the TinyLlama chat-template prompt. To decode only the generated completion, slice off the input-token prefix:

```python
outputs = model.generate(
    input_ids,
    max_new_tokens=100,
    do_sample=True,
    temperature=0.6,
    repetition_penalty=1.2,
    pad_token_id=tokenizer.eos_token_id,
)

generated_tokens = outputs[0, input_ids.shape[-1]:]
response = tokenizer.decode(
    generated_tokens,
    skip_special_tokens=True,
).strip()
```

For reproducible comparisons, use the same generation settings for both models and set a fixed random seed. Greedy decoding (`do_sample=False`) is another option when deterministic output is preferred.

**Adapter-loading note:** `tinyllama-finetuned/` is saved as a PEFT adapter checkpoint. To evaluate this adapter directly, load the base model first and then attach the adapter with `PeftModel.from_pretrained`. Alternatively, load the merged checkpoint from `tinyllama-merged/` with `AutoModelForCausalLM.from_pretrained`. Do not treat an adapter-only directory as a standalone full-model checkpoint.

Example of loading the adapter for inference:

```python
base_model = AutoModelForCausalLM.from_pretrained(
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    torch_dtype=torch.float16,
    device_map="auto",
)

fine_tuned_model = PeftModel.from_pretrained(
    base_model,
    "./tinyllama-finetuned",
)
```

### IFEval Benchmark

IFEval evaluates instruction-following using verifiable constraints, for example:

- Start or end the response with a required phrase.
- Include or exclude specified keywords.
- Follow a required number of words or paragraphs.
- Use a specified format, such as JSON.
- Follow capitalization requirements.

IFEval reports four related accuracy metrics:

| Metric | Meaning |
|---|---|
| Prompt-level Strict Accuracy | Percentage of prompts for which all verifiable instructions are satisfied under strict evaluation |
| Instruction-level Strict Accuracy | Percentage of individual verifiable instructions satisfied under strict evaluation |
| Prompt-level Loose Accuracy | Prompt-level accuracy using IFEval's defined loose evaluation procedure |
| Instruction-level Loose Accuracy | Instruction-level accuracy using IFEval's defined loose evaluation procedure |

Loose accuracy is not an unrestricted allowance for formatting mistakes. It applies the benchmark's defined response-normalization checks before evaluating whether an instruction is followed. See the IFEval implementation and paper in the [References](#references).

### Running IFEval

The notebook runs the benchmark separately for the merged fine-tuned model and the base model. The output directories used by those evaluation cells are:

```text
./lm_eval_outputs_merged/
./lm_eval_outputs_base/
```

Equivalent command-line invocations are:

```bash
# Fine-tuned merged model
lm_eval \
  --model hf \
  --model_args pretrained=./tinyllama-merged,dtype=float16 \
  --tasks ifeval \
  --batch_size auto \
  --output_path ./lm_eval_outputs_merged

# Base model
lm_eval \
  --model hf \
  --model_args pretrained=TinyLlama/TinyLlama-1.1B-Chat-v1.0,dtype=float16 \
  --tasks ifeval \
  --batch_size auto \
  --output_path ./lm_eval_outputs_base
```

### Status of the Saved IFEval Results

The notebook's saved comparison output is internally inconsistent and should be regenerated before publishing a definitive Base-versus-Fine-Tuned improvement claim:

- The plain-text representation of the saved comparison reports Base-model values of **7.67%** (instruction-level strict), **8.27%** (instruction-level loose), **3.51%** (prompt-level strict), and **4.25%** (prompt-level loose).
- The HTML representation of that same saved comparison displays different Base-model values: **12.55%**, **13.15%**, **8.51%**, and **9.25%**, respectively.
- Both representations display the same Fine-Tuned values: **34.65%** (instruction-level strict), **36.45%** (instruction-level loose), **20.33%** (prompt-level strict), and **22.55%** (prompt-level loose).

In addition, the evaluation cells write their outputs to `lm_eval_outputs_base/` and `lm_eval_outputs_merged/`, while the comparison cell in the current notebook reads from `results_base/` and `results_finetuned/`. Those paths do not match. Therefore, the cached comparison does not establish which Base-model values correspond to the two evaluation runs shown in the notebook.

For this reason, this README does **not** publish a definitive Base-model score or percentage-point improvement. The Fine-Tuned figures above are the values displayed in the saved comparison output, but the comparison should still be regenerated from the correct output folders before the results are treated as reproducible benchmark results.

At minimum, update the comparison-cell paths to:

```python
output_dir_base = "./lm_eval_outputs_base/"
output_dir_ft = "./lm_eval_outputs_merged/"

final_df = create_comparison_table(
    output_dir_base,
    output_dir_ft,
)
```

The extraction function should also select the JSON file that actually contains `results.ifeval`, and should raise an error if that result is missing. It should not silently fall back to an arbitrary JSON file in the directory. After correcting the paths and extraction logic, rerun both evaluations, regenerate the comparison table, and replace this status note with the newly verified metrics.

---

## Installation and Setup

### Requirements

The notebook metadata records Python **3.11.7**. This is the Python version associated with the saved notebook metadata; it is not a guarantee that every other Python version or hardware environment has been tested.

The supplied `requirements.txt` includes PyTorch, Transformers, Datasets, PEFT, Accelerate, Hugging Face Hub, Pandas, Safetensors, and `lm-eval`. However, the notebook also imports `python-dotenv`, and running it as a notebook requires a Jupyter environment. These packages are not currently listed in the supplied requirements file.

The project loads the `google/gemma-3-4b-it` tokenizer and uses the `eval_strategy` argument in `TrainingArguments`. Use a Transformers version with Gemma 3 support and this argument; the installation command below uses Transformers 4.50.0 or newer.

### 1. Clone the Repository

The project is a subdirectory of the main repository:

```bash
git clone https://github.com/hrnm2003/Natural-Language-Processing.git
cd Natural-Language-Processing/LLM-Instruction-Tuning
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS and Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

Install the packages listed in the supplied file:

```bash
pip install -r requirements.txt
```

Then install the notebook's additional requirements and ensure that the Transformers version supports the Gemma 3 tokenizer used in the comparison:

```bash
pip install --upgrade "transformers>=4.50.0" python-dotenv notebook ipykernel
```

For reproducible environments, update `requirements.txt` to include `python-dotenv`, `notebook`, and `ipykernel`, raise the Transformers minimum version to at least `4.50.0`, and then record or lock the exact versions used for a successful run. The dependency ranges currently in `requirements.txt` are not a fully pinned environment.

### 4. Configure the Hugging Face Token

The notebook calls `load_dotenv()` and then authenticates using:

```python
login(os.getenv("HUGGINGFACE_TOKEN"))
```

Create a `.env` file in the project directory:

```env
HUGGINGFACE_TOKEN=your_huggingface_access_token
```

Use a Hugging Face access token appropriate for the repositories you need to access. Some model repositories may require that you accept their terms or obtain access through Hugging Face before downloading their tokenizer files. Never commit `.env` or publish the token.

### 5. Hardware Considerations

The notebook loads TinyLlama in FP16 and uses `device_map="auto"` for model placement. A CUDA-capable GPU is recommended for practical training and evaluation. The notebook does not document the exact GPU model, VRAM capacity, CUDA version, or host RAM used for the recorded run, so a precise hardware requirement cannot be stated from the available project files.

---

## Running the Notebook

Start Jupyter:

```bash
jupyter notebook LLM_SFT_LORA_Evaluation.ipynb
```

Open `LLM_SFT_LORA_Evaluation.ipynb` and execute the cells in order. The workflow downloads the dataset and model/tokenizer files from Hugging Face, prepares the training subset, trains LoRA adapters, saves and merges the model, and then runs the qualitative and IFEval evaluation sections.

The training and IFEval stages can require substantial GPU memory, disk space, and execution time. The IFEval runs download or load the relevant benchmark and model assets, so allow for the additional storage required by the base and merged checkpoints and their result files.

---

## Reproducibility Notes and Recommended Notebook Fixes

The README documents the behavior of the supplied notebook. The following implementation changes are recommended before treating the experiment as a fully reproducible evaluation:

1. **Use a reproducible dataset split.** The current code selects the first 2,000 training examples and has no validation split. Consider shuffling with a fixed seed and creating separate train and validation subsets.
2. **Evaluate during training.** The current `eval_strategy="no"` disables validation during training. Add an evaluation dataset and an appropriate evaluation strategy if you need to monitor overfitting or select a checkpoint.
3. **Consider assistant-only loss masking.** The current data collator computes causal-language-modeling loss over the non-padding sequence tokens. If the intended SFT objective is to train only on Assistant responses, prepare labels that mask user and other non-target tokens.
4. **Fix qualitative response decoding.** Slice generated tokens after the input sequence, as shown in [Qualitative Evaluation](#qualitative-evaluation), rather than decoding the prompt and completion together.
5. **Load the adapter correctly.** Use `PeftModel.from_pretrained(base_model, adapter_path)` for the adapter checkpoint, or evaluate the merged checkpoint as a full causal language model.
6. **Align IFEval output paths.** Read the results from `lm_eval_outputs_base/` and `lm_eval_outputs_merged/`, which are the folders written by the evaluation cells.
7. **Validate the result JSON.** Select the JSON file containing `results.ifeval`; fail clearly if it is missing or ambiguous.
8. **Control randomness.** Set and record Python, NumPy, and PyTorch seeds and use consistent generation parameters when comparing Base and Fine-Tuned outputs.
9. **Record the environment.** Save Python, PyTorch, Transformers, PEFT, Datasets, Accelerate, and `lm-eval` versions, along with GPU and CUDA details.
10. **Expand evaluation coverage.** Use more qualitative prompts and, where appropriate, a separate Persian-language evaluation set. The current tokenizer comparison uses only one English and one Persian sample.

These are recommended changes to the notebook implementation; they should not be interpreted as already completed by the current notebook.

---

## Known Limitations and Future Improvements

- **Limited training subset:** Only the first 2,000 records of the 29,980-record training split are used.
- **No validation split:** The current workflow does not hold out a validation set and does not evaluate during training.
- **Loss masking:** The current data collator does not implement Assistant-only loss masking.
- **Tokenizer sample size:** The tokenizer comparison uses one English sample and one Persian sentence. Token counts from these examples are not a general benchmark of language coverage or model quality.
- **Qualitative evaluation size:** Only five prompts are used, and the recorded Fine-Tuned outputs do not satisfy all requested constraints.
- **Generation reproducibility:** Sampling is enabled in the qualitative generation code (`do_sample=True`); without controlled seeds, repeated runs can produce different responses.
- **Adapter inference:** The saved adapter and merged model are different artifact types and must be loaded using the appropriate loading procedure.
- **IFEval comparison:** The saved notebook output contains inconsistent Base-model values and the comparison cell references directories different from those created by the evaluation cells. The comparative scores must be regenerated before reporting a definitive improvement.
- **Hardware documentation:** The notebook does not record the exact GPU, VRAM, CUDA, or host RAM configuration.
- **Dependency pinning:** The supplied requirements file uses minimum-version ranges rather than a fully pinned lock file, and it omits `python-dotenv` and Jupyter packages used to run the notebook.

---

## References

- [Tulu 3 SFT Personas Instruction-Following Dataset](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following)
- [TinyLlama 1.1B Chat Model](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
- [Gemma 2 2B Instruction-Tuned Model](https://huggingface.co/google/gemma-2-2b-it)
- [Gemma 3 4B Instruction-Tuned Model](https://huggingface.co/google/gemma-3-4b-it)
- [Llama 3.1 8B Model](https://huggingface.co/meta-llama/Llama-3.1-8B)
- [Hugging Face PEFT Documentation](https://huggingface.co/docs/peft/index)
- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers/index)
- [Transformers Gemma 3 Documentation](https://huggingface.co/docs/transformers/v4.50.0/model_doc/gemma3)
- [EleutherAI LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness)
- [IFEval: Instruction-Following Evaluation for Large Language Models](https://arxiv.org/abs/2311.07911)
