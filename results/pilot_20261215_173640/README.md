# First QLoRA pilot

We ran our technical pilot on Google Colab on 15 December 2026. We checked the exported notebook and archive after the run. The code cells match `notebooks/01_pilote_qlora.ipynb` at commit `7934f5f93472bd63e9b292a61605a649e13956f1`.

## Training

We used Qwen2.5-1.5B-Instruct at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` on a Tesla T4 with 14.6 GiB of memory. We loaded the base model in NF4 with double quantization and FP16 computation. We trained LoRA adapters on `q_proj` and `v_proj`, with rank 8, alpha 16 and dropout 0.05.

Our corpus contained 50 training pairs and 3 validation pairs from separate families. We trained for one epoch with batch size 1, gradient accumulation 4, learning rate 0.0001 and seed 42. The longest training sequence contained 327 tokens, below our limit of 1024. The masking checks passed for all training and validation pairs, so the loss used only the target JSON and its end token.

The run completed 13 optimizer steps in 45.3939 seconds. The average training loss was 0.812792. The notebook table reports a final validation loss of 1.374118 and validation token accuracy of 0.701154. Its displayed training loss, 1.188500, is the last logged value rather than the average over the run. Token accuracy measures predictions with the correct preceding tokens supplied. It does not measure complete JSON extraction.

We trained 1,089,536 parameters, about 0.0705% of the model. The notebook checked that all 112 trainable adapter tensors changed. It then saved the adapter, loaded a fresh base model and checked every saved adapter tensor for exact equality after reloading. The exported safetensors file contains 112 FP32 tensors with 1,089,536 parameters. The 4-bit quantization applies to the base model.

## Extraction results

We used deterministic generation and validated the complete response directly with our Pydantic schema, without removing Markdown fences.

| Check | Before training | After training | After reloading |
| --- | ---: | ---: | ---: |
| Schema-valid response | 1/3 | 1/3 | 1/3 |
| Correct intent with a schema-valid response | 1/3 | 1/3 | 1/3 |
| Exact target JSON | 0/3 | 0/3 | 0/3 |

All three generated responses stayed identical across the three stages. The first two responses contain Markdown fences and omit the intent. The Bayern example also invents a strict foot constraint and uses unsupported fields. The refinement example returns `min_age: 22` instead of `max_age: 22` and omits the required clarification. A schema-valid response can therefore still have the wrong meaning.

We confirmed that training, saving and reloading work. We observed no improvement in extraction on these three examples. Our validation set covers only `recommend` and `refine`, and later turns use the annotated conversation history. It cannot establish performance across all six intentions or in a complete conversation. Our independent final test set remains reserved.

## Evidence and environment

`resultats.json` is copied unchanged from the exported archive. It records versions, model revision, data IDs, training metrics and the generated responses. We independently checked its IDs and targets against our current corpus and recomputed its Pydantic scores. All 30 local unit tests passed using the project venv. We inspected the notebook outputs without executing its uploaded code locally. The notebook contains 11 code cells executed in order and no recorded error outputs. It includes non-blocking warnings about optional Hugging Face authentication, bitsandbytes internals and tokenizer configuration alignment.

Colab used Python 3.13.18, PyTorch 2.14.1+cu130 and CUDA 13.0. Library versions were Transformers 4.57.6, TRL 0.24.0, PEFT 0.18.1, Accelerate 1.12.0, bitsandbytes 0.49.2 and datasets 4.4.2. We installed no GPU packages locally.

Anaëlle keeps the original files outside the repository on her Desktop:

- `scoutbot_pilote_20261215_173640.zip`, containing the adapter, tokenizer and report. SHA-256 `9a6e9d0855aa8aca773ae7928e9aa0b276d273e9ce04b1602da41512245c7b75`.
- `Copie_de_01_pilote_qlora.ipynb`, containing the executed cells and validation table. SHA-256 `c8b7122876c3d9b2a558720b82c40a67dddb6feebcdeefbcf5d5b174d684e293`.

The archive passed its ZIP integrity check. These files should be retained for our experiment record. Grégoire will need a separate copy of the archive to recover the trained adapter; it is not included in Git. Its shared storage location remains to be agreed. The adapter requires the base model at the recorded revision. The exported adapter configuration leaves its base revision empty, so the revision in our report must be preserved.

We have stopped after this technical validation. The notebook still needs our planned review for simple English explanations and a structure consistent with our coursework. We used AI assistance to inspect the exports, check the results and prepare this record. We have not started a larger corpus or another training run.
