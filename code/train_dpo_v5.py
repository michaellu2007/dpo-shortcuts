"""DPO trainer for v5 ablations (learning-rate sweep, SC beta sweep, and bf16-loaded 4B).

Uses identical hyperparameters, LoRA target modules, and chat-template rendering
as train_dpo.py, but loads the base model explicitly in bf16 on a single CUDA
device (avoiding FP32/meta-device CPU offload errors on sharded 4B checkpoints)
and saves the full TRL log_history (rewards/chosen, rewards/rejected, logps) to
metrics.json.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from chat import render_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--loss-type", choices=["sigmoid", "sigmoid_norm", "dpo_nll"], default="sigmoid")
    ap.add_argument("--nll-weight", type=float, default=1.0)
    ap.add_argument("--max-length", type=int, default=512)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in open(args.data)]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    data = [{
        "prompt": render_prompt(tokenizer, r["prompt"]),
        "chosen": r["chosen"],
        "rejected": r["rejected"],
    } for r in rows]
    ds = Dataset.from_list(data)

    steps_per_epoch = math.ceil(len(ds) / (args.batch_size * args.grad_accum))
    total_steps = math.ceil(args.epochs * steps_per_epoch)

    if args.loss_type == "sigmoid":
        trl_loss_type = ["sigmoid"]
        trl_loss_weights = None
    elif args.loss_type == "sigmoid_norm":
        trl_loss_type = ["sigmoid_norm"]
        trl_loss_weights = None
    else:  # dpo_nll (RPO / CPO-style chosen-likelihood anchor)
        trl_loss_type = ["sigmoid", "sft"]
        trl_loss_weights = [1.0, args.nll_weight]

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}
    )

    cfg_kwargs = dict(
        output_dir=str(args.out),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.1 * total_steps)),
        logging_steps=10,
        save_strategy="no",
        bf16=True,
        seed=args.seed,
        beta=args.beta,
        loss_type=trl_loss_type,
        max_length=args.max_length,
        gradient_checkpointing=True,
        precompute_ref_log_probs=True,
        report_to=[],
    )
    if trl_loss_weights is not None:
        cfg_kwargs["loss_weights"] = trl_loss_weights
    cfg = DPOConfig(**cfg_kwargs)
    peft_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    t0 = time.time()
    trainer = DPOTrainer(
        model=model, args=cfg, train_dataset=ds,
        peft_config=peft_cfg, processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(args.out / "adapter"))
    tokenizer.save_pretrained(str(args.out / "adapter"))
    out_metrics = {
        "wall_seconds": round(time.time() - t0, 1),
        "max_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "train_pairs": len(ds),
        "model": args.model,
        "epochs": args.epochs,
        "lr": args.lr,
        "beta": args.beta,
        "loss_type": args.loss_type,
        "nll_weight": args.nll_weight,
        "max_length": args.max_length,
        "seed": args.seed,
        "last_metrics": trainer.state.log_history[-1],
        "log_history": trainer.state.log_history,
    }
    (args.out / "metrics.json").write_text(json.dumps(out_metrics, indent=2, default=str))
    print(json.dumps({k: v for k, v in out_metrics.items() if k != "log_history"}, indent=2, default=str))


if __name__ == "__main__":
    main()
