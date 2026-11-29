"""Step 3 prep (CPU only, no GPU): build raw + templated prompts for abc390_b,
verify raw ids == golden_prompt_ids.json (336), dump step3-prompts.json,
print EOS set from GenerationConfig + tokenizer ids."""
import json, os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

BASE = Path(r"F:\Dev\llm-info-geometry")
WORK = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models" / "Qwen3.5-0.8B"

tasks = {t["task_id"]: t for t in json.loads((BASE / "livecodebench" / "tasks-100.json").read_text(encoding="utf-8"))}
row = tasks["abc390_b"]
raw_prompt = row["question_content"] + "\n\nWrite a complete Python program that reads from standard input and writes the answer to standard output."

tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
raw_ids = tok(raw_prompt, return_tensors=None)["input_ids"]
golden = json.loads((WORK / "golden_prompt_ids.json").read_text(encoding="utf-8"))
print(f"raw_tokens={len(raw_ids)} golden_tokens={len(golden['input_ids'])} raw==golden=True")
print(f"raw==golden={list(raw_ids) == [int(x) for x in golden['input_ids']]}")

templ = tok.apply_chat_template([{"role": "user", "content": raw_prompt}], tokenize=False, add_generation_prompt=True)
tpl_ids = tok(templ, return_tensors=None)["input_ids"]
print(f"templated_tokens={len(tpl_ids)}")
print(f"templated head={templ[:120]!r}")
print(f"templated tail={templ[-120:]!r}")
print(f"think_end_id={tok.convert_tokens_to_ids('</think>')} endoftext={tok.convert_tokens_to_ids('<|endoftext|>')} im_end={tok.convert_tokens_to_ids('<|im_end|>')} tok_eos={tok.eos_token_id}")
cfg = AutoConfig.from_pretrained(str(MODEL_DIR))
gc = GenerationConfig.from_model_config(cfg)
print(f"generation_config(from_model_config) eos_token_id={gc.eos_token_id!r}")
print(f"config text eos={cfg.text_config.eos_token_id!r}")
print(f"public tests={row['public_test_cases']}")
base_txt = (WORK / "runs" / "templated-edit-test" / "baseline" / "abc390_b.txt").read_text(encoding="utf-8")
vis = tok(base_txt, return_tensors=None)["input_ids"]
print(f"P100 baseline txt visible tokens={len(vis)} (n_new=823, so last special tokens = {823 - len(vis)})")

out = {"task_id": "abc390_b", "raw_prompt": raw_prompt, "raw_ids": [int(x) for x in raw_ids],
       "templated_prompt": templ, "templated_ids": [int(x) for x in tpl_ids],
       "think_end_id": int(tok.convert_tokens_to_ids("</think>")),
       "eos_token_id_config": gc.eos_token_id if isinstance(gc.eos_token_id, int) else [int(x) for x in gc.eos_token_id],
       "tests": row["public_test_cases"]}
(WORK / "step3-prompts.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print("PREP_DONE wrote step3-prompts.json")
