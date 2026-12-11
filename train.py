"""Local CPU integration test or explicit single-GPU 4-bit adapter pilot."""

import argparse
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

MODEL = "Qwen/Qwen4-35B-A3B"
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def tiny():
    return Qwen4MoeForCausalLM(
        Qwen4MoeTextConfig(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            hc_lowrank=16,
            indexer_head_dim=16,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            layer_types=["full_attention"],
            ple_layer_ids=[],
            ngram_vocab_size_base=256,
            split_ngram_parts=1,
            max_position_embeddings=512,
        )
    )


def load():
    from transformers import (
        AutoTokenizer,
        BitsAndBytesConfig,
        Qwen4MoeForConditionalGeneration,
    )

    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_properties(0).total_memory < 44 * 2**30
    ):
        raise RuntimeError(
            "Full checkpoint requires a separate high-memory GPU. Use --smoke locally."
        )
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = Qwen4MoeForConditionalGeneration.from_pretrained(
        MODEL,
        revision=REV,
        dtype=torch.bfloat16,
        device_map={"": 0},
        quantization_config=quant,
    )
    return base, tok


def encode(messages, tok):
    if tok is None:
        prompt = list(messages[0]["content"].encode())
        answer = list(messages[1]["content"].encode()) + [0]
    else:
        prompt = tok.apply_chat_template(
            messages[:1],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        answer = tok.encode(messages[1]["content"], add_special_tokens=False) + [
            tok.eos_token_id
        ]
    return torch.tensor([prompt + answer]), torch.tensor(
        [[-100] * len(prompt) + answer]
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    p.add_argument("--arm", choices=["direct", "trace"], required=True)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = [
        json.loads(line)
        for line in Path("data", args.arm + ".jsonl").read_text().splitlines()
    ]
    if not 1 <= args.steps <= len(rows):
        p.error("steps out of range")
    random.Random(17).shuffle(rows)
    torch.manual_seed(17)
    args.out.mkdir(parents=True, exist_ok=False)
    base, tok = (tiny(), None) if args.smoke else load()
    target = (
        r".*layers\." + ("0" if args.smoke else "39") + r"\.self_attn\.(q_proj|v_proj)$"
    )
    model = get_peft_model(
        base,
        LoraConfig(r=8, lora_alpha=16, target_modules=target, task_type="CAUSAL_LM"),
    )
    model.train()
    params = [v for v in model.parameters() if v.requires_grad]
    if len(params) != 4:
        raise ValueError("Expected two LoRA matrix pairs")
    initial = [v.detach().clone() for v in params]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0)
    with (args.out / "loss.jsonl").open("x") as log:
        for row in rows[: args.steps]:
            ids, labels = encode(row["messages"], tok)
            optimizer.zero_grad(set_to_none=True)
            loss = model(
                input_ids=ids.to(model.device),
                labels=labels.to(model.device),
                use_cache=False,
            ).loss
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            print(
                json.dumps(
                    dict(
                        id=row["id"],
                        loss=loss.item(),
                        grad_norm=norm.item(),
                        smoke=args.smoke,
                        targets=int((labels != -100).sum()),
                    ),
                    allow_nan=False,
                ),
                file=log,
                flush=True,
            )
    if not any(not torch.equal(a, b) for a, b in zip(initial, params)):
        raise ValueError("No update")
    model.save_pretrained(args.out / "adapter", save_embedding_layers=False)
    print(args.arm, "smoke" if args.smoke else "full", args.steps, "updates verified")


if __name__ == "__main__":
    main()
