# probe_step2.py -- Step 2 pre-flight: config, weight inventory, golden prompt tokens.
import json, os
import numpy as np
from safetensors import safe_open

MODEL_DIR = r"F:\Dev\llm-info-geometry\models\Qwen3.5-0.8B"
path = os.path.join(MODEL_DIR, "model.safetensors-00001-of-00001.safetensors")
with open(os.path.join(MODEL_DIR, "config.json")) as f:
    cfg = json.load(f)
tc = cfg["text_config"]
print("[config] layer_types =", tc["layer_types"])
print("[config] tie_word_embeddings =", cfg.get("tie_word_embeddings"), "| vocab =", tc["vocab_size"], "| hidden =", tc["hidden_size"], "| intermediate =", tc["intermediate_size"])
print("[config] num_hidden_layers =", tc["num_hidden_layers"], "| heads =", tc["num_attention_heads"], "| kv_heads =", tc["num_key_value_heads"], "| head_dim =", tc["head_dim"])
print("[config] linear heads =", tc["linear_num_key_heads"], tc["linear_num_value_heads"], "| k/v dim =", tc["linear_key_head_dim"], tc["linear_value_head_dim"], "| conv kernel =", tc["linear_conv_kernel_dim"])
print("[config] rms_norm_eps =", tc["rms_norm_eps"], "| attn_output_gate =", tc.get("attn_output_gate"), "| eos =", cfg.get("eos_token_id"))

total = 0
f32 = 0
names = []
with safe_open(path, framework="pt") as h:
    keys = list(h.keys())
    print("[safetensors] n_tensors =", len(keys))
    for k in sorted(keys):
        t = h.get_slice(k)
        shape = t.get_shape()
        dtype = t.get_dtype()
        n = 1
        for s in shape:
            n *= s
        total += n
        names.append((k, shape, str(dtype), n))
    has_lm_head = any("lm_head" in k for k in keys)
    has_emb = any("embed_tokens" in k for k in keys)
print("[safetensors] has_lm_head =", has_lm_head, "| has_embed_tokens =", has_emb)
print("[safetensors] total_params =", total, "| F32 bytes =", total * 4, f"({total*4/2**30:.3f} GiB)", "| F16 bytes =", total * 2, f"({total*2/2**30:.3f} GiB)")
# per-layer-type totals
full = gdn = 0
for k, shape, dtype, n in names:
    if ".layers." in k:
        li = int(k.split(".layers.")[1].split(".")[0])
        if tc["layer_types"][li] == "full_attention":
            full += n
        else:
            gdn += n
print("[safetensors] full-layer params (6 layers) =", full, "| gdn-layer params (18 layers) =", gdn)
emb_n = [n for k, s, d, n in names if "embed_tokens" in k]
print("[safetensors] embed_tokens params =", emb_n)
print("[safetensors] non-embed params =", total - sum(emb_n))
# FP32-stored tensors (A_log / norm weights)
for k, shape, dtype, n in names:
    if dtype != "BF16":
        print("[safetensors] non-BF16 tensor:", k, shape, dtype)

# golden prompt
with open(r"F:\Dev\llm-info-geometry\livecodebench\tasks-100.json", encoding="utf-8") as f:
    tasks = json.load(f)
task = [t for t in tasks if t["task_id"] == "abc390_b"][0]
prompt = task["question_content"] + "\n\nWrite a complete Python program that reads from standard input and writes the answer to standard output."
print("[golden] question_content chars =", len(task["question_content"]), "| prompt chars =", len(prompt))
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
ids_default = tok(prompt)["input_ids"]
ids_nospecial = tok(prompt, add_special_tokens=False)["input_ids"]
print("[golden] tokens default =", len(ids_default), "| add_special_tokens=False =", len(ids_nospecial), "| equal =", ids_default == ids_nospecial)
print("[golden] ids[:12] =", ids_default[:12])
print("[golden] ids[-8:] =", ids_default[-8:])
print("[golden] public tests =", task["public_test_cases"])
with open(r"F:\Dev\rx590-py-explore\golden_prompt_ids.json", "w") as f:
    json.dump({"task_id": "abc390_b", "input_ids": ids_default, "prompt": prompt}, f)
print("[golden] wrote golden_prompt_ids.json, T =", len(ids_default))

# resolve the GDN per-layer param count: list layer-1 and layer-3 keys
with safe_open(path, framework="pt") as h:
    for li in (1, 3):
        ks = sorted(k for k in h.keys() if f".layers.{li}." in k)
        tot = 0
        for k in ks:
            s = h.get_slice(k).get_shape()
            n = 1
            for d in s: n *= d
            tot += n
            print(f"[layer{li}] {k} {s}")
        print(f"[layer{li}] total params = {tot}")
