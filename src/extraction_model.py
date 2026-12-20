"""Load the final ScoutBot adapter and its evaluated hybrid extraction callback."""

import hashlib
import json
from functools import partial
from pathlib import Path

from src.extraction_hybrid import extract_hybrid


ADAPTER_PATH = Path(__file__).resolve().parents[1] / "artifacts/extraction_v2"
CACHE_PATH = ADAPTER_PATH.parents[1] / "models/hf"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
WEIGHTS_SHA256 = "889e4d2362c067c3c489f65329a16120241bba4a6a7b21a06f9869c960bb7769"
CONFIG_SHA256 = "d05f26e29fd1b7a5a7e58dd3b15a376d30832e492009a11d7f956cffa9b018ee"

#text files may have windows line endings after checkout
TOKENIZER_HASHES = {
    "adapter_config.json": "c70949901d0347a6084788d8d19a0d777225c6d847f510378fdcd03156f73f71",
    "tokenizer.json": "5eee858c5123a4279c3e1f7b81247343f356ac767940b2692a928ad929543214",
    "tokenizer_config.json": "7c88cdf76ee7ad1e8369321f75a74b7572779865b4ff5a7a288f4e840558a9b3",
    "special_tokens_map.json": "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd",
    "added_tokens.json": "58b54bbe36fc752f79a24a271ef66a0a0830054b4dfad94bde757d851968060b",
    "chat_template.jinja": "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f",
}


def verify_adapter(path=ADAPTER_PATH):
    """Check that the bundle matches the evaluated continued V2 candidate."""
    path = Path(path)
    if hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError("The adapter weights do not match ScoutBot V2.")
    for name, expected in TOKENIZER_HASHES.items():
        data = (path / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"The adapter or tokenizer file changed: {name}")
    config = json.loads((path / "inference_config.json").read_text(encoding="utf-8"))
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(canonical).hexdigest() != CONFIG_SHA256:
        raise ValueError("The inference configuration does not match the evaluated V2 prompt.")
    return config


def load_extractor(catalogue, path=ADAPTER_PATH):
    """Return the extractor callback used by dialogue.answer; load the model once."""
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    config = verify_adapter(path)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    model_kwargs = {"revision": MODEL_REVISION, "cache_dir": CACHE_PATH, "use_safetensors": True}
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        use_bf16 = torch.cuda.get_device_properties(device).major >= 8 and torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype)
        model_kwargs.update(quantization_config=quantization, dtype=compute_dtype, device_map={"": 0})
    else:
        #cpu inference needs more memory and has not been evaluated on our held-out set
        device = torch.device("cpu")
        compute_dtype = torch.float32
        model_kwargs.update(dtype=compute_dtype, device_map={"": "cpu"})
    #use the pinned local snapshot first; only contact the hub if it is missing
    try:
        base = AutoModelForCausalLM.from_pretrained(MODEL_ID, local_files_only=True, **model_kwargs)
    except OSError:
        base = AutoModelForCausalLM.from_pretrained(MODEL_ID, **model_kwargs)
    if device.type == "cuda":
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    #keep PEFT on the CPU placement already used to load the base model
    adapter_kwargs = {"device_map": model_kwargs["device_map"]} if device.type == "cpu" else {}
    model = PeftModel.from_pretrained(base, path, is_trainable=False, autocast_adapter_dtype=True, **adapter_kwargs)
    model.eval()
    return partial(extract_hybrid, model, tokenizer, config=config, catalogue=catalogue,
                   device=device, compute_dtype=compute_dtype)
