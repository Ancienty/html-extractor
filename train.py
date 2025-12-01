"""
Local Training Script for HTML Extractor using Unsloth + Qwen2.5-0.5B-Instruct

This script trains on pre-generated data from train.jsonl.
For full pipeline with data generation, use train_modal.py on Modal.com.

Usage:
    python train.py --epochs 3 --lr 2e-4
    python train.py --data train.jsonl --output ./model_output

Requirements:
    - GPU with 8GB+ VRAM (RTX 3060 or better)
    - Linux/WSL recommended for Unsloth
    - pip install unsloth transformers datasets trl peft
"""

import argparse
import json
import logging
import os
from pathlib import Path
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_environment():
    """Check that required packages are available."""
    missing = []
    
    try:
        import torch
        if not torch.cuda.is_available():
            logger.warning("⚠️ CUDA not available. Training will be slow on CPU.")
        else:
            logger.info(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
            logger.info(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    except ImportError:
        missing.append("torch")
    
    try:
        import unsloth
        logger.info("✅ Unsloth available")
    except ImportError:
        logger.warning("⚠️ Unsloth not available. Install with: pip install unsloth")
        missing.append("unsloth")
    
    try:
        from transformers import AutoModelForCausalLM
        logger.info("✅ Transformers available")
    except ImportError:
        missing.append("transformers")
    
    try:
        from trl import SFTTrainer
        logger.info("✅ TRL available")
    except ImportError:
        missing.append("trl")
    
    if missing:
        raise ImportError(f"Missing packages: {', '.join(missing)}")
    
    return True


def load_training_data(data_path: str) -> list[dict]:
    """Load training data from JSONL file."""
    data = []
    
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                example = json.loads(line.strip())
                
                # Validate structure
                if 'conversations' in example:
                    data.append(example)
                elif 'input' in example and 'target' in example:
                    # Convert old format to new format
                    data.append({
                        "conversations": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": example['input']},
                            {"role": "assistant", "content": example['target']}
                        ]
                    })
            except json.JSONDecodeError:
                continue
    
    logger.info(f"📊 Loaded {len(data)} training examples")
    return data


SYSTEM_PROMPT = """You are a JSON extraction engine. Extract article metadata from the provided content and output ONLY valid JSON.

Required fields:
- title: Article headline
- date: Publication date (ISO format preferred)
- description: Brief summary or first paragraph
- image_url: Main image URL if available
- source_name: Publisher/website name
- article_url: Original article URL if available

Rules:
- Output ONLY the JSON object, no markdown, no explanation
- Use null for missing fields
- Keep description under 500 characters"""


def train_with_unsloth(
    training_data: list[dict],
    output_dir: str,
    num_epochs: int = 3,
    learning_rate: float = 2e-4,
    batch_size: int = 2,
    gradient_accumulation: int = 4
):
    """Train using Unsloth (recommended)."""
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template
    from datasets import Dataset
    from trl import SFTTrainer
    from transformers import TrainingArguments
    
    logger.info("=" * 60)
    logger.info("🚀 TRAINING WITH UNSLOTH")
    logger.info("=" * 60)
    
    # Load model
    logger.info("📥 Loading Qwen2.5-0.5B-Instruct...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/Qwen2.5-0.5B-Instruct",
        max_seq_length=2048,
        load_in_4bit=True,
        dtype=None,
    )
    
    # Apply LoRA
    logger.info("🔧 Applying LoRA adapters (r=16)...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    
    # Set chat template
    tokenizer = get_chat_template(tokenizer, chat_template="chatml")
    
    # Prepare dataset
    logger.info(f"📊 Preparing dataset with {len(training_data)} examples...")
    
    def format_example(example):
        text = tokenizer.apply_chat_template(
            example["conversations"],
            tokenize=False,
            add_generation_prompt=False
        )
        return {"text": text}
    
    dataset = Dataset.from_list(training_data)
    dataset = dataset.map(format_example, remove_columns=dataset.column_names)
    
    # Split
    split = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split["train"]
    eval_dataset = split["test"]
    
    logger.info(f"📚 Train: {len(train_dataset)}, Eval: {len(eval_dataset)}")
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        fp16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        optim="adamw_8bit",
        seed=42,
    )
    
    # Trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
        dataset_text_field="text",
        max_seq_length=2048,
        packing=False,
    )
    
    # Train
    logger.info("🏋️ Starting training...")
    logger.info(f"   Epochs: {num_epochs}")
    logger.info(f"   Learning rate: {learning_rate}")
    logger.info(f"   Effective batch: {batch_size * gradient_accumulation}")
    
    trainer.train()
    
    # Save
    final_path = os.path.join(output_dir, "final")
    logger.info(f"💾 Saving model to {final_path}...")
    
    model.save_pretrained_merged(
        final_path,
        tokenizer,
        save_method="merged_16bit",
    )
    
    logger.info("✅ Training complete!")
    return final_path


def train_with_transformers(
    training_data: list[dict],
    output_dir: str,
    num_epochs: int = 3,
    learning_rate: float = 2e-4,
    batch_size: int = 1,
    gradient_accumulation: int = 8
):
    """Fallback training using transformers (slower, but works without Unsloth)."""
    import torch
    from transformers import (
        AutoModelForCausalLM, 
        AutoTokenizer,
        TrainingArguments,
        BitsAndBytesConfig
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from datasets import Dataset
    from trl import SFTTrainer
    
    logger.info("=" * 60)
    logger.info("🔧 TRAINING WITH TRANSFORMERS (fallback)")
    logger.info("=" * 60)
    
    # Load model with 4-bit quantization
    logger.info("📥 Loading Qwen2.5-0.5B-Instruct...")
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B-Instruct",
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    
    # Prepare for training
    model = prepare_model_for_kbit_training(model)
    
    # LoRA config
    lora_config = LoraConfig(
        r=16,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    logger.info(f"🔧 LoRA trainable params: {model.print_trainable_parameters()}")
    
    # Prepare dataset
    logger.info(f"📊 Preparing dataset...")
    
    def format_example(example):
        messages = example["conversations"]
        text = tokenizer.apply_chat_template(messages, tokenize=False)
        return {"text": text}
    
    dataset = Dataset.from_list(training_data)
    dataset = dataset.map(format_example, remove_columns=dataset.column_names)
    
    split = dataset.train_test_split(test_size=0.1, seed=42)
    
    # Training
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        fp16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        load_best_model_at_end=True,
        seed=42,
    )
    
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        args=training_args,
        dataset_text_field="text",
        max_seq_length=2048,
    )
    
    logger.info("🏋️ Starting training...")
    trainer.train()
    
    # Save
    final_path = os.path.join(output_dir, "final")
    logger.info(f"💾 Saving model to {final_path}...")
    
    # Merge and save
    model = model.merge_and_unload()
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    
    logger.info("✅ Training complete!")
    return final_path


def main():
    parser = argparse.ArgumentParser(description="Train HTML extractor model")
    parser.add_argument("--data", default="train.jsonl", help="Training data file")
    parser.add_argument("--output", default="./model_output", help="Output directory")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size")
    parser.add_argument("--no-unsloth", action="store_true", help="Don't use Unsloth")
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("🚀 HTML EXTRACTOR - LOCAL TRAINING")
    logger.info("=" * 60)
    logger.info(f"   Data: {args.data}")
    logger.info(f"   Output: {args.output}")
    logger.info(f"   Epochs: {args.epochs}")
    logger.info(f"   Learning rate: {args.lr}")
    
    # Check environment
    check_environment()
    
    # Load data
    if not os.path.exists(args.data):
        logger.error(f"❌ Training data not found: {args.data}")
        logger.info("Generate data first with: modal run train_modal.py --generate-only --input-dir raw_htmls")
        return
    
    training_data = load_training_data(args.data)
    
    if len(training_data) < 10:
        logger.error(f"❌ Not enough training data: {len(training_data)}")
        return
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Train
    try:
        if args.no_unsloth:
            raise ImportError("Unsloth disabled by flag")
        
        final_path = train_with_unsloth(
            training_data=training_data,
            output_dir=args.output,
            num_epochs=args.epochs,
            learning_rate=args.lr,
            batch_size=args.batch_size,
        )
    except ImportError as e:
        logger.warning(f"⚠️ Unsloth not available: {e}")
        logger.info("Falling back to transformers training...")
        
        final_path = train_with_transformers(
            training_data=training_data,
            output_dir=args.output,
            num_epochs=args.epochs,
            learning_rate=args.lr,
            batch_size=max(1, args.batch_size // 2),  # Smaller batch for transformers
        )
    
    logger.info("\n" + "=" * 60)
    logger.info("🎉 TRAINING COMPLETE!")
    logger.info("=" * 60)
    logger.info(f"""
Model saved to: {final_path}

Test with:
    python -c "from inference import HTMLExtractor; e = HTMLExtractor(); print(e.extract(open('raw_htmls/0000001.html').read()).to_dict())"
""")


if __name__ == "__main__":
    main()
