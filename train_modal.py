"""
Modal.com Training Script for HTML Extractor using Unsloth + Qwen2.5-0.5B-Instruct

This script:
1. Generates training data directly from JSON-LD / OpenGraph metadata
2. Fine-tunes Qwen2.5-0.5B-Instruct with LoRA using Unsloth
3. Exports model (plus optional GGUF) for production use

Usage:
    modal run train_modal.py --input-dir raw_htmls --epochs 3
    modal run train_modal.py --download-only
    modal run train_modal.py --generate-only --input-dir raw_htmls
"""

import modal
import json
import os
import re
import tarfile
import tempfile
from pathlib import Path
from datetime import datetime

# Modal app setup
app = modal.App("html-extractor-qwen")

# Volume for persistent storage
volume = modal.Volume.from_name("html-extractor-vol", create_if_missing=True)

# Base image with all dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    # Install git first (required for unsloth from source)
    .apt_install("git")
    .pip_install(
        # Core ML
        "torch>=2.1.0",
        "transformers>=4.44.0",
        "datasets>=2.14.0",
        "accelerate>=0.25.0",
        "torchvision>=0.16.0",
        "peft>=0.7.0",
        "trl>=0.7.0",
        "bitsandbytes>=0.41.0",
        # Data processing
        "beautifulsoup4>=4.12.0",
        "lxml>=4.9.0",
        "markdownify>=0.11.0",
        "feedparser>=6.0.0",
        # Utilities
        "tqdm>=4.66.0",
        "pydantic>=2.0.0",
    )
    # Install unsloth separately after git is available
    .run_commands(
        "pip install 'unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git'",
        # Install flash-attention for speed (optional, may fail)
        "pip install flash-attn --no-build-isolation || true"
    )
)


# =============================================================================
# CONFIGURATION (embedded for Modal isolation)
# =============================================================================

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

USER_TEMPLATE = """Extract article metadata from this content:

{metadata_section}

CONTENT:
{content}"""

MAX_MARKDOWN_CHARS = 4000
MAX_METADATA_CHARS = 500


def format_metadata_section(meta_tags: dict | None) -> str:
    """Format extracted meta tags into a readable section."""
    if not meta_tags:
        return "METADATA:\nNo metadata available"
    
    lines = ["METADATA:"]
    key_map = {
        "og:title": "Title",
        "og:description": "Description", 
        "og:image": "Image",
        "og:url": "URL",
        "og:site_name": "Source",
        "twitter:title": "Title",
        "twitter:description": "Description",
        "twitter:image": "Image",
        "article:published_time": "Date",
        "article:modified_time": "Modified",
        "author": "Author",
    }
    
    seen_values = set()
    for key, label in key_map.items():
        if key in meta_tags and meta_tags[key]:
            value = str(meta_tags[key])[:200]
            if value not in seen_values:
                lines.append(f"- {label}: {value}")
                seen_values.add(value)
    
    return "\n".join(lines) if len(lines) > 1 else "METADATA:\nNo metadata available"


# =============================================================================
# HTML PREPROCESSING
# =============================================================================

def preprocess_html(raw_html: str) -> tuple[str, dict, list[dict]]:
    """
    Preprocess HTML to extract markdown content and metadata.
    
    Returns:
        Tuple of (markdown_content, meta_tags_dict)
    """
    from bs4 import BeautifulSoup
    import markdownify
    
    meta_tags = {}
    json_ld_data = []
    
    try:
        soup = BeautifulSoup(raw_html, 'lxml')
    except:
        try:
            soup = BeautifulSoup(raw_html, 'html.parser')
        except:
            return "", {}
    
    # Extract meta tags
    for meta in soup.find_all('meta'):
        # OpenGraph
        prop = meta.get('property', '')
        if prop.startswith('og:') or prop.startswith('article:'):
            meta_tags[prop] = meta.get('content', '')
        
        # Twitter
        name = meta.get('name', '')
        if name.startswith('twitter:'):
            meta_tags[name] = meta.get('content', '')
        
        # Standard meta
        if name in ('author', 'description', 'keywords'):
            meta_tags[name] = meta.get('content', '')
    
    # Capture canonical URL
    canonical = soup.find('link', rel=lambda x: x and 'canonical' in x.lower())
    if canonical and canonical.get('href'):
        meta_tags['canonical_url'] = canonical.get('href')
    
    # Extract JSON-LD
    for script in soup.find_all('script', type='application/ld+json'):
        try:
            ld_data = json.loads(script.string or '{}')
            if isinstance(ld_data, dict):
                json_ld_data.append(ld_data)
                if ld_data.get('@type') in ('NewsArticle', 'Article', 'BlogPosting'):
                    if 'headline' in ld_data:
                        meta_tags['og:title'] = ld_data['headline']
                    if 'description' in ld_data:
                        meta_tags['og:description'] = ld_data['description']
                    if 'datePublished' in ld_data:
                        meta_tags['article:published_time'] = ld_data['datePublished']
                    if 'image' in ld_data:
                        img = ld_data['image']
                        if isinstance(img, str):
                            meta_tags['og:image'] = img
                        elif isinstance(img, dict):
                            meta_tags['og:image'] = img.get('url', '')
                        elif isinstance(img, list) and img:
                            meta_tags['og:image'] = img[0] if isinstance(img[0], str) else img[0].get('url', '')
            elif isinstance(ld_data, list):
                json_ld_data.extend([item for item in ld_data if isinstance(item, dict)])
        except:
            pass
    
    # Remove unwanted elements
    for element in soup.find_all(['script', 'style', 'nav', 'footer', 'header', 'aside', 'iframe', 'noscript']):
        element.decompose()
    
    # Remove comments
    from bs4 import Comment
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()
    
    # Get body content
    body = soup.find('body') or soup
    
    # Convert to markdown
    try:
        markdown = markdownify.markdownify(
            str(body),
            heading_style="ATX",
            strip=['script', 'style', 'nav', 'footer', 'aside']
        )
        
        # Clean up markdown
        markdown = re.sub(r'\n{3,}', '\n\n', markdown)
        markdown = re.sub(r'[ \t]+\n', '\n', markdown)
        markdown = markdown.strip()
        
        # Truncate if needed
        if len(markdown) > MAX_MARKDOWN_CHARS:
            markdown = markdown[:MAX_MARKDOWN_CHARS] + "\n\n[Content truncated...]"
        
    except Exception as e:
        # Fallback to plain text
        markdown = body.get_text(separator='\n', strip=True)[:MAX_MARKDOWN_CHARS]
    
    return markdown, meta_tags, json_ld_data


def build_structured_target(meta_tags: dict, json_ld: list[dict]) -> dict | None:
    """
    Build training target using structured data (JSON-LD, meta tags).
    
    Returns:
        Dictionary with title/date/description... or None if insufficient data.
    """
    def sanitize(value: str | None, max_len: int = 500) -> str | None:
        if not value:
            return None
        value = str(value).strip().replace('\xa0', ' ')
        if not value:
            return None
        if len(value) > max_len:
            value = value[:max_len].rstrip() + "..."
        return value
    
    def json_ld_target() -> dict | None:
        for item in json_ld:
            if not isinstance(item, dict):
                continue
            item_type = item.get('@type') or item.get('type')
            if isinstance(item_type, list):
                item_types = [t.lower() for t in item_type if isinstance(t, str)]
            elif isinstance(item_type, str):
                item_types = [item_type.lower()]
            else:
                item_types = []
            
            if not any(t in ('newsarticle', 'article', 'blogposting') for t in item_types):
                continue
            
            title = sanitize(item.get('headline') or item.get('name'))
            if not title:
                continue
            
            date = sanitize(
                item.get('datePublished') or
                item.get('dateCreated') or
                item.get('dateModified')
            )
            
            description = sanitize(item.get('description') or item.get('abstract'))
            
            image = item.get('image')
            image_url = None
            if isinstance(image, str):
                image_url = image
            elif isinstance(image, dict):
                image_url = image.get('url') or image.get('contentUrl')
            elif isinstance(image, list) and image:
                first_img = image[0]
                if isinstance(first_img, str):
                    image_url = first_img
                elif isinstance(first_img, dict):
                    image_url = first_img.get('url') or first_img.get('contentUrl')
            
            publisher = item.get('publisher')
            source_name = None
            if isinstance(publisher, dict):
                source_name = sanitize(publisher.get('name'), 200)
            elif isinstance(publisher, str):
                source_name = sanitize(publisher, 200)
            
            article_url = item.get('url')
            if isinstance(article_url, dict):
                article_url = article_url.get('@id') or article_url.get('url')
            
            return {
                "title": title,
                "date": date,
                "description": description,
                "image_url": image_url,
                "source_name": source_name,
                "article_url": article_url,
            }
        return None
    
    def meta_tag_target() -> dict | None:
        title = sanitize(
            meta_tags.get('og:title') or
            meta_tags.get('twitter:title') or
            meta_tags.get('title')
        )
        if not title:
            return None
        
        description = sanitize(
            meta_tags.get('og:description') or
            meta_tags.get('twitter:description') or
            meta_tags.get('description')
        )
        
        return {
            "title": title,
            "date": sanitize(meta_tags.get('article:published_time') or meta_tags.get('article:modified_time')),
            "description": description,
            "image_url": meta_tags.get('og:image') or meta_tags.get('twitter:image'),
            "source_name": sanitize(meta_tags.get('og:site_name')),
            "article_url": meta_tags.get('og:url') or meta_tags.get('canonical_url'),
        }
    
    target = json_ld_target() or meta_tag_target()
    if not target:
        return None
    
    # Ensure at least title and one of description/date
    if not target.get('title'):
        return None
    if not target.get('description') and not target.get('date'):
        return None
    
    return target


# =============================================================================
# DATA GENERATION (STRUCTURED FAST-PATH)
# =============================================================================

@app.function(
    image=image,
    timeout=3600,
    volumes={"/models": volume}
)
def generate_training_data(html_files: list[tuple[str, str]], use_cache: bool = True) -> list[dict]:
    """
    Generate training data directly from structured metadata (JSON-LD, OpenGraph).
    This is deterministic, fast, and matches the fast-path inference logic.
    """
    from tqdm import tqdm
    
    cache_path = "/models/training_data_cache.jsonl"
    
    if use_cache and os.path.exists(cache_path):
        print(f"📂 Loading cached training data from {cache_path}")
        cached = []
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                cached.append(json.loads(line))
        if cached:
            print(f"✅ Loaded {len(cached)} cached examples")
            return cached
    
    print("🔄 Generating new training data via structured extraction...")
    training_examples: list[dict] = []
    skipped = 0
    
    for filename, html_content in tqdm(html_files, desc="Generating"):
        try:
            markdown, meta_tags, json_ld = preprocess_html(html_content)
            if len(markdown) < 100:
                skipped += 1
                continue
            
            target = build_structured_target(meta_tags, json_ld)
            if not target:
                skipped += 1
                continue
            
            if not target.get("description"):
                first_para = markdown.split("\n\n", 1)[0]
                if first_para:
                    snippet = first_para[:500].strip()
                    target["description"] = snippet + ("..." if len(first_para) > 500 else "")
            
            user_content = USER_TEMPLATE.format(
                metadata_section=format_metadata_section(meta_tags),
                content=markdown
            )
            
            example = {
                "conversations": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}
                ],
                "source_file": filename
            }
            training_examples.append(example)
            
            if len(training_examples) % 100 == 0:
                print(f"✅ Generated {len(training_examples)} examples")
        
        except Exception as e:
            skipped += 1
            print(f"⚠️ Error processing {filename}: {type(e).__name__}: {str(e)[:120]}")
    
    print("\n📊 Generation Summary:")
    print(f"   Total files: {len(html_files)}")
    print(f"   Successful: {len(training_examples)}")
    print(f"   Skipped: {skipped}")
    success_rate = (len(training_examples) / len(html_files) * 100) if html_files else 0
    print(f"   Success rate: {success_rate:.1f}%")
    
    if not training_examples:
        raise ValueError("Structured extraction failed for all files. Check HTML quality.")
    
    sample = training_examples[0]
    sample_target = json.loads(sample["conversations"][2]["content"])
    print("\n📋 Sample training pair:")
    print(f"   Title: {sample_target.get('title', 'N/A')[:80]}")
    print(f"   Date: {sample_target.get('date', 'N/A')}")
    print(f"   Description: {sample_target.get('description', 'N/A')[:80]}...")
    
    print(f"💾 Saving {len(training_examples)} examples to cache...")
    with open(cache_path, "w", encoding="utf-8") as f:
        for ex in training_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    volume.commit()
    
    print(f"✅ Generated {len(training_examples)} training examples")
    return training_examples


# =============================================================================
# MODEL TRAINING WITH UNSLOTH
# =============================================================================

@app.function(
    image=image,
    gpu="H100",
    timeout=7200,  # 2 hours
    volumes={"/models": volume}
)
def train_model(
    training_data: list[dict],
    num_epochs: int = 3,
    learning_rate: float = 2e-4,
    batch_size: int = 4
) -> str:
    """
    Train Qwen2.5-0.5B-Instruct using Unsloth with LoRA.
    
    The key difference from T5: we train ONLY on the assistant's JSON output,
    not the input content (train_on_source=False).
    This prevents the model from mimicking input format.
    """
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from unsloth.chat_templates import get_chat_template
    
    print("=" * 60)
    print("🚀 QWEN2.5-0.5B TRAINING WITH UNSLOTH")
    print("=" * 60)
    
    # Load model with Unsloth (4-bit quantization for efficiency)
    print("📥 Loading Qwen2.5-0.5B-Instruct...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/Qwen2.5-0.5B-Instruct",
        max_seq_length=2048,
        load_in_4bit=True,
        dtype=None,  # Auto-detect
    )
    
    # Apply LoRA adapters
    print("🔧 Applying LoRA adapters (r=16)...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",  # Memory optimization
        random_state=42,
    )
    
    # Set chat template
    tokenizer = get_chat_template(
        tokenizer,
        chat_template="chatml",
    )
    
    # Ensure pad token is set (required for batched training)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print("   Set pad_token = eos_token")
    
    # Validate training data
    print(f"📊 Validating {len(training_data)} training examples...")
    valid_data = []
    for ex in training_data:
        try:
            # Check structure
            if "conversations" not in ex or len(ex["conversations"]) != 3:
                continue
            
            # Check assistant response is valid JSON
            assistant_content = ex["conversations"][2]["content"]
            parsed = json.loads(assistant_content)
            
            # Must have title
            if not parsed.get("title") or len(str(parsed.get("title", ""))) < 3:
                continue
            
            valid_data.append(ex)
        except:
            continue
    
    print(f"✅ Valid examples: {len(valid_data)}/{len(training_data)}")
    
    if len(valid_data) < 50:
        raise ValueError(f"Not enough valid training data: {len(valid_data)}. Need at least 50.")
    
    # Prepare dataset
    print(f"📊 Preparing dataset with {len(valid_data)} examples...")
    
    def format_example(example):
        """Format conversation for training."""
        text = tokenizer.apply_chat_template(
            example["conversations"],
            tokenize=False,
            add_generation_prompt=False
        )
        return {"text": text}
    
    dataset = Dataset.from_list(valid_data)
    dataset = dataset.map(format_example, remove_columns=["conversations", "source_file"])
    
    # Split into train/eval
    split = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split["train"]
    eval_dataset = split["test"]
    
    print(f"📚 Train: {len(train_dataset)}, Eval: {len(eval_dataset)}")
    
    # Training arguments
    output_dir = "/models/qwen-html-extractor"
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        fp16=False,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        optim="adamw_8bit",  # Memory efficient optimizer
        seed=42,
    )
    
    # Create trainer (train_on_source=False ensures loss is only on assistant JSON)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
        dataset_text_field="text",
        max_seq_length=2048,
        packing=False,  # Don't pack sequences for JSON output
        train_on_source=False,  # Only compute loss on assistant portion
    )
    
    # Train
    print("🏋️ Starting training...")
    print(f"   Epochs: {num_epochs}")
    print(f"   Learning rate: {learning_rate}")
    print(f"   Batch size: {batch_size} x 4 = {batch_size * 4} effective")
    
    trainer.train()
    
    # Save final model
    final_path = "/models/qwen-html-extractor-final"
    print(f"💾 Saving model to {final_path}...")
    
    # Merge LoRA weights and save
    model.save_pretrained_merged(
        final_path,
        tokenizer,
        save_method="merged_16bit",  # Full precision for deployment
    )
    
    # Also save in 4-bit GGUF format for fast CPU inference
    print("📦 Exporting GGUF for CPU inference...")
    try:
        model.save_pretrained_gguf(
            "/models/qwen-html-extractor-gguf",
            tokenizer,
            quantization_method="q4_k_m"
        )
        print("✅ GGUF export successful")
    except Exception as e:
        print(f"⚠️ GGUF export failed (optional): {e}")
    
    volume.commit()
    
    print("✅ Training complete!")
    return final_path


# =============================================================================
# DOWNLOAD FUNCTION
# =============================================================================

@app.function(
    image=image,
    volumes={"/models": volume},
    timeout=1800
)
def package_model() -> bytes:
    """Package trained model for download."""
    import tarfile
    import io
    
    model_path = "/models/qwen-html-extractor-final"
    
    if not os.path.exists(model_path):
        raise ValueError(f"Model not found at {model_path}. Run training first.")
    
    print(f"📦 Packaging model from {model_path}...")
    
    # Create tar archive
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as tar:
        tar.add(model_path, arcname="model_output/final")
        
        # Include GGUF if available
        gguf_path = "/models/qwen-html-extractor-gguf"
        if os.path.exists(gguf_path):
            tar.add(gguf_path, arcname="model_output/gguf")
    
    buffer.seek(0)
    print(f"✅ Package created: {buffer.getbuffer().nbytes / 1024 / 1024:.1f} MB")
    return buffer.read()


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

@app.local_entrypoint()
def main(
    input_dir: str = "raw_htmls",
    epochs: int = 3,
    learning_rate: float = 2e-4,
    download_only: bool = False,
    generate_only: bool = False,
    no_cache: bool = False,
):
    """
    Main entry point for Modal training pipeline.
    
    Args:
        input_dir: Directory containing HTML files
        epochs: Number of training epochs (default: 3 for LoRA)
        learning_rate: Learning rate (default: 2e-4)
        download_only: Only download existing model
        generate_only: Only generate training data
        no_cache: Force regenerate training data
    """
    
    if download_only:
        print("📥 Downloading trained model...")
        model_bytes = package_model.remote()
        
        output_path = "model_output_modal.tar.gz"
        with open(output_path, 'wb') as f:
            f.write(model_bytes)
        
        print(f"✅ Model saved to {output_path}")
        print("Extract with: tar -xzf model_output_modal.tar.gz")
        return
    
    # Load HTML files
    print(f"📂 Loading HTML files from {input_dir}...")
    html_dir = Path(input_dir)
    
    if not html_dir.exists():
        raise ValueError(f"Directory not found: {input_dir}")
    
    html_files = []
    for f in sorted(html_dir.glob("*.html")):
        try:
            content = f.read_text(encoding='utf-8', errors='ignore')
            if len(content) > 500:  # Skip tiny files
                html_files.append((f.name, content))
        except Exception as e:
            print(f"⚠️ Error reading {f}: {e}")
    
    print(f"📄 Loaded {len(html_files)} HTML files")
    
    if len(html_files) == 0:
        raise ValueError("No HTML files found!")
    
    # Generate training data
    print("\n" + "=" * 60)
    print("📊 STEP 1: GENERATE TRAINING DATA")
    print("=" * 60)
    
    training_data = generate_training_data.remote(
        html_files=html_files,
        use_cache=not no_cache
    )
    
    print(f"✅ Got {len(training_data)} training examples")
    
    # Check minimum data requirement
    if len(training_data) < 50:
        print(f"❌ ERROR: Only {len(training_data)} examples generated. Need at least 50.")
        print("   Structured metadata was missing in most files.")
        print("   Check that the HTML contains JSON-LD or OpenGraph tags and try again.")
        return
    
    # Save local copy
    with open("train.jsonl", 'w', encoding='utf-8') as f:
        for ex in training_data:
            f.write(json.dumps(ex, ensure_ascii=False) + '\n')
    print("💾 Saved train.jsonl locally")
    
    if generate_only:
        print("✅ Data generation complete (--generate-only flag)")
        return
    
    # Train model
    print("\n" + "=" * 60)
    print("🏋️ STEP 2: TRAIN QWEN MODEL")
    print("=" * 60)
    
    model_path = train_model.remote(
        training_data=training_data,
        num_epochs=epochs,
        learning_rate=learning_rate
    )
    
    print(f"✅ Model trained and saved to {model_path}")
    
    # Download
    print("\n" + "=" * 60)
    print("📥 STEP 3: DOWNLOAD MODEL")
    print("=" * 60)
    
    model_bytes = package_model.remote()
    
    output_path = "model_output_modal.tar.gz"
    with open(output_path, 'wb') as f:
        f.write(model_bytes)
    
    print(f"✅ Model saved to {output_path}")
    print("\n" + "=" * 60)
    print("🎉 TRAINING COMPLETE!")
    print("=" * 60)
    print(f"""
Next steps:
1. Extract model:
   tar -xzf model_output_modal.tar.gz

2. Test extraction:
   python -c "from inference import HTMLExtractor; e = HTMLExtractor(); print(e.extract(open('raw_htmls/0000001.html').read()))"

3. For production, consider using the GGUF model for CPU inference.
""")
