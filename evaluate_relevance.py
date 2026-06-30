#!/usr/bin/env python3
"""
Image-Text Relevance Evaluation using MLLM-as-Judge (LLaVA).

This script evaluates the alignment between text summaries and their associated
images using LLaVA as a multimodal judge.

Component 2 of MM-Eval: Assessing Image-to-Text Relevance ($S_{relevance}$)

Usage:
    # Test single example:
    python evaluate_relevance.py test-single --input data/summary_images.csv --row_index 0
    
    # Batch evaluation:
    python evaluate_relevance.py evaluate-batch --input data/summary_images.csv --output results/relevance_results.csv
    
    # Via pipeline runner:
    bash scripts/run_local.sh --component relevance
"""

import os
import sys
import json
import argparse
import re
import io
import ast
import gc
import lmdb
import pandas as pd
import numpy as np
from typing import List, Optional, Tuple, Dict, Any
from PIL import Image
from tqdm import tqdm

import torch
from transformers import AutoProcessor, BitsAndBytesConfig

# Import both LLaVA v1.5 and v1.6 (LLaVA-NeXT) model classes
try:
    from transformers import LlavaForConditionalGeneration  # v1.5
except ImportError:
    LlavaForConditionalGeneration = None

try:
    from transformers import LlavaNextForConditionalGeneration  # v1.6 / LLaVA-NeXT
except ImportError:
    LlavaNextForConditionalGeneration = None


# ============================================================================
# PROMPT LOADING
# ============================================================================

def load_prompts(prompts_file: str = "prompts.json") -> Dict[str, str]:
    """
    Load prompt templates from external JSON file.
    
    Args:
        prompts_file: Path to the prompts JSON file
        
    Returns:
        Dictionary with 'together' and 'individual' prompt templates
        
    Raises:
        FileNotFoundError: If prompts file does not exist
        ValueError: If required prompt templates are missing
    """
    if not os.path.exists(prompts_file):
        print(f"❌ Prompts file not found: {prompts_file}")
        print(f"   Please ensure the prompts file exists at the specified path.")
        print(f"   You can create it by copying the template from the documentation.")
        raise FileNotFoundError(f"Prompts file not found: {prompts_file}")
    
    try:
        with open(prompts_file, 'r') as f:
            prompts_config = json.load(f)
    except json.JSONDecodeError as e:
        print(f"❌ Error parsing prompts file: {prompts_file}")
        print(f"   {e}")
        raise ValueError(f"Invalid JSON in prompts file: {prompts_file}") from e
    
    relevance_prompts = prompts_config.get('relevance', {})
    
    # Validate required prompts exist
    if 'together' not in relevance_prompts or 'template' not in relevance_prompts.get('together', {}):
        print(f"❌ Missing 'relevance.together.template' in {prompts_file}")
        raise ValueError(f"Missing 'relevance.together.template' in prompts file")
    
    if 'individual' not in relevance_prompts or 'template' not in relevance_prompts.get('individual', {}):
        print(f"❌ Missing 'relevance.individual.template' in {prompts_file}")
        raise ValueError(f"Missing 'relevance.individual.template' in prompts file")
    
    prompts = {
        "together": relevance_prompts['together']['template'],
        "individual": relevance_prompts['individual']['template']
    }
    
    print(f"   ✅ Loaded prompts from {prompts_file}")
    
    return prompts


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def load_config(config_path: str = "configurations.json") -> dict:
    """Load configuration from JSON file."""
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        return config
    except FileNotFoundError:
        print(f"❌ Config file not found: {config_path}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"❌ Error parsing config file: {e}")
        sys.exit(1)


def normalize_path(path: str) -> str:
    """Normalize path for LMDB key lookup."""
    normalized = path.replace('\\', '/')
    while '//' in normalized:
        normalized = normalized.replace('//', '/')
    return normalized


def get_image_from_lmdb(env, key: str) -> Image.Image:
    """Load image from LMDB database."""
    key = normalize_path(key)
    with env.begin() as txn:
        value = txn.get(key.encode())
        if value is None:
            raise KeyError(f"Key '{key}' not found in LMDB.")
        image_bytes = io.BytesIO(value)
        image = Image.open(image_bytes)
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        return image


def parse_image_paths(image_paths_str: str) -> List[str]:
    """Parse image paths from string (could be JSON list or Python list literal)."""
    if pd.isna(image_paths_str) or not image_paths_str:
        return []
    
    # Try to parse as Python literal (e.g., "['path1', 'path2']")
    try:
        paths = ast.literal_eval(image_paths_str)
        if isinstance(paths, list):
            return [str(p) for p in paths]
    except (ValueError, SyntaxError):
        pass
    
    # Try to parse as JSON
    try:
        paths = json.loads(image_paths_str)
        if isinstance(paths, list):
            return [str(p) for p in paths]
    except json.JSONDecodeError:
        pass
    
    # If single path string
    if isinstance(image_paths_str, str) and image_paths_str.strip():
        return [image_paths_str.strip()]
    
    return []


def parse_llava_output(output_text: str) -> Tuple[Optional[int], str]:
    """
    Parse LLaVA output to extract score and reasoning.
    
    Args:
        output_text: Raw output from LLaVA
        
    Returns:
        Tuple of (score, reasoning)
    """
    score = None
    
    # Try multiple patterns to extract score (in order of preference)
    score_patterns = [
        r'^(\d)',                              # Starts with a digit (since prompt ends with "SCORE:")
        r'SCORE:\s*(\d)',                     # SCORE: 4
        r'\bscore[:\s]+(\d)\b',               # score: 4 or score 4
        r'\[(\d)\]',                           # [4]
        r'\((\d)\)',                           # (4)
        r'(\d)\s*/\s*5',                       # 4/5
        r'(\d)\s+out\s+of\s+5',                # 4 out of 5
        r'^\s*(\d)\s*$',                       # Single digit with whitespace
    ]
    
    for pattern in score_patterns:
        score_match = re.search(pattern, output_text, re.IGNORECASE | re.MULTILINE)
        if score_match:
            try:
                score = int(score_match.group(1))
                # Validate score is in range 1-5
                if score >= 1 and score <= 5:
                    break
                else:
                    score = None
            except (ValueError, IndexError):
                continue
    
    # If still no score, try to find any standalone digit 1-5 in the text
    if score is None:
        # Look for common patterns like "I would rate this a 4" or "Rating: 4"
        fallback_patterns = [
            r'rate[sd]?\s+(?:this\s+)?(?:a\s+)?(\d)',
            r'rating[:\s]+(\d)',
            r'give[s]?\s+(?:this\s+)?(?:a\s+)?(\d)',
        ]
        for pattern in fallback_patterns:
            match = re.search(pattern, output_text, re.IGNORECASE)
            if match:
                try:
                    score = int(match.group(1))
                    if score >= 1 and score <= 5:
                        break
                    else:
                        score = None
                except (ValueError, IndexError):
                    continue
    
    # Try to extract reasoning
    reasoning_match = re.search(r'REASONING:\s*(.+)', output_text, re.IGNORECASE | re.DOTALL)
    if reasoning_match:
        reasoning = reasoning_match.group(1).strip()
        # Clean up reasoning - remove any trailing special tokens or newlines
        reasoning = re.sub(r'\s*<[^>]+>\s*', '', reasoning)
        reasoning = reasoning.strip()
    else:
        # Use the full output as reasoning if pattern not found
        reasoning = output_text.strip()
    
    return score, reasoning


def normalize_score(score: int) -> float:
    """Normalize score from 1-5 to 0-1 range."""
    if score is None:
        return 0.0
    return (score - 1) / 4.0


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_llava_model(
    model_name: str,
    use_flash_attention: bool = True,
    use_4bit: bool = False,
    device: str = "auto"
) -> Tuple[Any, Any]:
    """
    Load LLaVA model and processor.
    
    Args:
        model_name: HuggingFace model ID
        use_flash_attention: Whether to use Flash Attention 2
        use_4bit: Whether to use 4-bit quantization
        device: Device to load model on
        
    Returns:
        Tuple of (model, processor)
    """
    print(f"🤖 Loading LLaVA model: {model_name}")
    
    # Prepare model loading kwargs
    model_kwargs = {
        "torch_dtype": torch.float16,
        "low_cpu_mem_usage": True,
    }
    
    # Device mapping
    if device == "auto":
        model_kwargs["device_map"] = "auto"
    elif device == "cuda":
        model_kwargs["device_map"] = {"": 0}
    else:
        model_kwargs["device_map"] = {"": "cpu"}
    
    # Flash Attention 2
    if use_flash_attention:
        try:
            model_kwargs["attn_implementation"] = "flash_attention_2"
            print("   ⚡ Using Flash Attention 2")
        except Exception as e:
            print(f"   ⚠️ Flash Attention 2 not available: {e}")
    
    # 4-bit quantization
    if use_4bit:
        try:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            model_kwargs["quantization_config"] = bnb_config
            print("   📦 Using 4-bit quantization")
        except Exception as e:
            print(f"   ⚠️ 4-bit quantization not available: {e}")
    
    # Determine which model class to use based on model name
    # LLaVA v1.6 / LLaVA-NeXT models use LlavaNextForConditionalGeneration
    is_llava_next = any(x in model_name.lower() for x in ['v1.6', 'llava-next', '1.6'])
    
    if is_llava_next:
        if LlavaNextForConditionalGeneration is None:
            raise ImportError("LlavaNextForConditionalGeneration not available. Update transformers: pip install -U transformers")
        ModelClass = LlavaNextForConditionalGeneration
        print(f"   📌 Detected LLaVA v1.6/NeXT model, using LlavaNextForConditionalGeneration")
    else:
        if LlavaForConditionalGeneration is None:
            raise ImportError("LlavaForConditionalGeneration not available. Update transformers: pip install -U transformers")
        ModelClass = LlavaForConditionalGeneration
        print(f"   📌 Detected LLaVA v1.5 model, using LlavaForConditionalGeneration")
    
    # Load model
    try:
        model = ModelClass.from_pretrained(
            model_name,
            **model_kwargs
        )
        print(f"   ✅ Model loaded successfully")
    except Exception as e:
        # Fallback without flash attention
        if "flash" in str(e).lower():
            print(f"   ⚠️ Retrying without Flash Attention...")
            model_kwargs.pop("attn_implementation", None)
            model = ModelClass.from_pretrained(
                model_name,
                **model_kwargs
            )
            print(f"   ✅ Model loaded (without Flash Attention)")
        else:
            raise
    
    # Load processor
    processor = AutoProcessor.from_pretrained(model_name)
    print(f"   ✅ Processor loaded")
    
    return model, processor


# ============================================================================
# EVALUATION FUNCTIONS
# ============================================================================

def evaluate_single_sample(
    model,
    processor,
    summary_text: str,
    images: List[Image.Image],
    prompts: Dict[str, str],
    multi_image_mode: str = "together",
    max_new_tokens: int = 512,
    include_reasoning: bool = True
) -> Dict[str, Any]:
    """
    Evaluate a single sample (summary + images).
    
    Args:
        model: LLaVA model
        processor: LLaVA processor
        summary_text: Text summary to evaluate
        images: List of PIL images
        prompts: Dictionary with 'together' and 'individual' prompt templates
        multi_image_mode: "together" or "individual"
        max_new_tokens: Maximum tokens for generation
        include_reasoning: Whether to include reasoning in output
        
    Returns:
        Dictionary with evaluation results
    """
    num_images = len(images)
    
    # Handle edge case: no images
    if num_images == 0:
        return {
            "score": None,
            "score_normalized": None,
            "reasoning": "No images provided for evaluation.",
            "num_images": 0,
            "mode": multi_image_mode
        }
    
    device = next(model.parameters()).device
    
    if multi_image_mode == "together" or num_images == 1:
        # Evaluate all images together
        prompt = prompts["together"].format(
            summary_text=summary_text,
            num_images=num_images
        )
        
        # Build conversation with multiple images
        content = []
        for _ in range(num_images):
            content.append({"type": "image"})
        content.append({"type": "text", "text": prompt})
        
        conversation = [{"role": "user", "content": content}]
        
        # Apply chat template
        text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
        
        # Process inputs
        inputs = processor(
            images=images,
            text=text_prompt,
            return_tensors="pt"
        ).to(device, torch.float16)
        
        # Generate
        input_len = inputs["input_ids"].shape[-1]
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=processor.tokenizer.pad_token_id
            )
        
        # Decode ONLY the newly generated tokens (strip the input prompt)
        generated_ids = output_ids[0][input_len:]
        output_text = processor.decode(generated_ids, skip_special_tokens=True).strip()
        
        # Fallback: if output still contains prompt delimiters, strip them
        if "[/INST]" in output_text:
            output_text = output_text.split("[/INST]")[-1].strip()
        elif "ASSISTANT:" in output_text:
            output_text = output_text.split("ASSISTANT:")[-1].strip()
        
        # Parse output
        score, reasoning = parse_llava_output(output_text)
        
        return {
            "score": score,
            "score_normalized": normalize_score(score) if score else None,
            "reasoning": reasoning if include_reasoning else None,
            "num_images": num_images,
            "mode": "together"
        }
    
    else:  # individual mode
        # Evaluate each image separately and average
        scores = []
        reasonings = []
        
        for i, img in enumerate(images):
            prompt = prompts["individual"].format(summary_text=summary_text)
            
            conversation = [{
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt}
                ]
            }]
            
            text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
            
            inputs = processor(
                images=[img],
                text=text_prompt,
                return_tensors="pt"
            ).to(device, torch.float16)
            
            input_len = inputs["input_ids"].shape[-1]
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=processor.tokenizer.pad_token_id
                )
            
            # Decode ONLY the newly generated tokens (strip the input prompt)
            generated_ids = output_ids[0][input_len:]
            output_text = processor.decode(generated_ids, skip_special_tokens=True).strip()
            
            # Fallback: if output still contains prompt delimiters, strip them
            if "[/INST]" in output_text:
                output_text = output_text.split("[/INST]")[-1].strip()
            elif "ASSISTANT:" in output_text:
                output_text = output_text.split("ASSISTANT:")[-1].strip()
            
            score, reasoning = parse_llava_output(output_text)
            
            if score is not None:
                scores.append(score)
            reasonings.append(f"[Image {i+1}] {reasoning}")
        
        # Compute average score
        avg_score = np.mean(scores) if scores else None
        avg_score_rounded = round(avg_score) if avg_score else None
        
        # Combine reasonings
        combined_reasoning = " | ".join(reasonings)
        
        return {
            "score": avg_score_rounded,
            "score_normalized": normalize_score(avg_score_rounded) if avg_score_rounded else None,
            "score_raw_avg": avg_score,
            "individual_scores": scores,
            "reasoning": combined_reasoning if include_reasoning else None,
            "num_images": num_images,
            "mode": "individual"
        }


# ============================================================================
# COMMAND HANDLERS
# ============================================================================

def test_single(args):
    """Test relevance evaluation on a single example."""
    print("\n" + "=" * 60)
    print("  Testing Single Example - Image-Text Relevance (LLaVA)")
    print("=" * 60)
    
    # Load configuration
    config = load_config(args.config)
    relevance_config = config.get('relevance', {})
    columns_config = config.get('evaluation', {}).get('columns', {})
    
    # Get column names
    id_col = columns_config.get('id', 'Article_ID')
    summary_col = columns_config.get('system_summary', 'generated_summary')
    selected_images_col = columns_config.get('selected_images', 'selected_images')
    
    # Get relevance parameters
    models_config = config.get('models', {})
    model_name = models_config.get('relevance_model', 'llava-hf/llava-1.5-7b-hf')
    multi_image_mode = relevance_config.get('multi_image_mode', 'together')
    include_reasoning = relevance_config.get('include_reasoning', True)
    max_new_tokens = relevance_config.get('max_new_tokens', 512)
    # Command-line args override config file
    use_flash_attention = getattr(args, 'use_flash_attention', False) or relevance_config.get('use_flash_attention', False)
    use_4bit = getattr(args, 'use_4bit', False) or relevance_config.get('use_4bit', False)
    lmdb_path = relevance_config.get('images_lmdb_path', 'data/Images_LMDBs/test_images.lmdb')
    prompts_file = relevance_config.get('prompts_file', 'prompts.json')
    
    # Load prompts from external file
    print(f"\n📝 Loading prompts from: {prompts_file}")
    prompts = load_prompts(prompts_file)
    
    # Load data
    print(f"\n📂 Loading data from: {args.input}")
    df = pd.read_csv(args.input)
    print(f"   Total rows: {len(df)}")
    
    # Validate columns
    missing_cols = []
    if summary_col not in df.columns:
        missing_cols.append(f"'{summary_col}' (for summary text)")
    if selected_images_col not in df.columns:
        missing_cols.append(f"'{selected_images_col}' (for image paths)")
    
    if missing_cols:
        print(f"\n❌ ERROR: Required column(s) not found!")
        for col in missing_cols:
            print(f"   - {col}")
        print(f"\n   Available columns: {list(df.columns)}")
        sys.exit(1)
    
    if args.row_index >= len(df):
        print(f"❌ Row index {args.row_index} out of range (max: {len(df) - 1})")
        sys.exit(1)
    
    row = df.iloc[args.row_index]
    
    # Get sample data
    summary_text = row.get(summary_col, "")
    image_paths_str = row.get(selected_images_col, "")
    image_paths = parse_image_paths(image_paths_str)
    
    print(f"\n📋 Sample Details:")
    print(f"   Row index: {args.row_index}")
    print(f"   ID: {row.get(id_col, 'N/A')}")
    print(f"   Summary length: {len(summary_text)} chars")
    print(f"   Number of images: {len(image_paths)}")
    print(f"   Multi-image mode: {multi_image_mode}")
    
    if image_paths:
        print(f"   Image paths:")
        for i, p in enumerate(image_paths[:5]):
            print(f"      {i+1}. {p}")
        if len(image_paths) > 5:
            print(f"      ... and {len(image_paths) - 5} more")
    
    print(f"\n📝 Summary text:")
    print(f"   {summary_text[:500]}{'...' if len(summary_text) > 500 else ''}")
    
    # Open LMDB
    print(f"\n📁 Opening LMDB: {lmdb_path}")
    if not os.path.exists(lmdb_path):
        print(f"❌ LMDB path not found: {lmdb_path}")
        sys.exit(1)
    
    lmdb_env = lmdb.open(lmdb_path, readonly=True, lock=False)
    
    # Load images
    print(f"\n🖼️  Loading images from LMDB...")
    images = []
    for img_path in image_paths:
        try:
            img = get_image_from_lmdb(lmdb_env, img_path)
            images.append(img)
            print(f"   ✅ Loaded: {img_path} ({img.size})")
        except Exception as e:
            print(f"   ⚠️ Failed to load {img_path}: {e}")
    
    lmdb_env.close()
    
    if not images:
        print("❌ No images could be loaded!")
        sys.exit(1)
    
    # Load model
    print(f"\n🤖 Loading model...")
    model, processor = load_llava_model(
        model_name=model_name,
        use_flash_attention=use_flash_attention,
        use_4bit=use_4bit,
        device=args.device
    )
    
    # Evaluate
    print(f"\n🧮 Evaluating relevance...")
    result = evaluate_single_sample(
        model=model,
        processor=processor,
        summary_text=summary_text,
        images=images,
        prompts=prompts,
        multi_image_mode=multi_image_mode,
        max_new_tokens=max_new_tokens,
        include_reasoning=include_reasoning
    )
    
    # Display results
    print(f"\n" + "=" * 60)
    print(f"  Results")
    print("=" * 60)
    print(f"   Mode: {result['mode']}")
    print(f"   Number of Images: {result['num_images']}")
    print(f"   Relevance Score: {result['score']}/5")
    print(f"   Normalized Score: {result['score_normalized']:.4f}" if result['score_normalized'] else "   Normalized Score: N/A")
    
    if result['mode'] == 'individual' and 'individual_scores' in result:
        print(f"   Individual Scores: {result['individual_scores']}")
        print(f"   Raw Average: {result.get('score_raw_avg', 'N/A'):.2f}")
    
    if result.get('reasoning'):
        print(f"\n   Reasoning:")
        reasoning_lines = result['reasoning'].split(' | ')
        for line in reasoning_lines:
            print(f"      {line}")
    
    print("\n✅ Test completed successfully!")
    
    # Cleanup
    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def evaluate_batch(args):
    """Run batch relevance evaluation."""
    print("\n" + "=" * 60)
    print("  Batch Evaluation - Image-Text Relevance (LLaVA)")
    print("=" * 60)
    
    # Load configuration
    config = load_config(args.config)
    relevance_config = config.get('relevance', {})
    eval_config = config.get('evaluation', {})
    columns_config = eval_config.get('columns', {})
    
    # Get column names
    id_col = columns_config.get('id', 'Article_ID')
    summary_col = columns_config.get('system_summary', 'generated_summary')
    selected_images_col = columns_config.get('selected_images', 'selected_images')
    
    # Get relevance parameters
    models_config = config.get('models', {})
    model_name = models_config.get('relevance_model', 'llava-hf/llava-1.5-7b-hf')
    multi_image_mode = relevance_config.get('multi_image_mode', 'together')
    include_reasoning = relevance_config.get('include_reasoning', True)
    max_new_tokens = relevance_config.get('max_new_tokens', 512)
    # Command-line args override config file
    use_flash_attention = getattr(args, 'use_flash_attention', False) or relevance_config.get('use_flash_attention', False)
    use_4bit = getattr(args, 'use_4bit', False) or relevance_config.get('use_4bit', False)
    lmdb_path = relevance_config.get('images_lmdb_path', 'data/Images_LMDBs/test_images.lmdb')
    prompts_file = relevance_config.get('prompts_file', 'prompts.json')
    
    # Load prompts from external file
    print(f"\n📝 Loading prompts from: {prompts_file}")
    prompts = load_prompts(prompts_file)
    
    # Get evaluation parameters
    max_rows = args.max_rows if args.max_rows else eval_config.get('max_instances')
    skip_rows = args.skip_rows if args.skip_rows else eval_config.get('skip_instances', 0)
    
    # Load data
    print(f"\n📂 Loading data from: {args.input}")
    df = pd.read_csv(args.input)
    total_rows = len(df)
    print(f"   Total rows in file: {total_rows}")
    
    # Validate columns
    missing_cols = []
    if summary_col not in df.columns:
        missing_cols.append(f"'{summary_col}' (for summary text)")
    if selected_images_col not in df.columns:
        missing_cols.append(f"'{selected_images_col}' (for image paths)")
    
    if missing_cols:
        print(f"\n❌ ERROR: Required column(s) not found!")
        for col in missing_cols:
            print(f"   - {col}")
        print(f"\n   Available columns: {list(df.columns)}")
        sys.exit(1)
    
    # Apply skip and max
    if skip_rows > 0:
        df = df.iloc[skip_rows:]
        print(f"   Skipping first {skip_rows} rows")
    
    if max_rows and max_rows < len(df):
        df = df.iloc[:max_rows]
        print(f"   Limiting to {max_rows} rows")
    
    print(f"   Rows to process: {len(df)}")
    
    # Open LMDB
    print(f"\n📁 Opening LMDB: {lmdb_path}")
    if not os.path.exists(lmdb_path):
        print(f"❌ LMDB path not found: {lmdb_path}")
        sys.exit(1)
    
    lmdb_env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False)
    
    # Load model
    print(f"\n🤖 Loading model...")
    model, processor = load_llava_model(
        model_name=model_name,
        use_flash_attention=use_flash_attention,
        use_4bit=use_4bit,
        device=args.device
    )
    
    print(f"\n🧮 Evaluating relevance...")
    print(f"   Model: {model_name}")
    print(f"   Multi-image mode: {multi_image_mode}")
    print(f"   Include reasoning: {include_reasoning}")
    
    # Process each row
    results = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        row_id = row.get(id_col, idx)
        summary_text = row.get(summary_col, "")
        image_paths_str = row.get(selected_images_col, "")
        image_paths = parse_image_paths(image_paths_str)
        
        # Load images
        images = []
        for img_path in image_paths:
            try:
                img = get_image_from_lmdb(lmdb_env, img_path)
                images.append(img)
            except Exception as e:
                # Silently skip failed images in batch mode
                continue
        
        # Evaluate
        try:
            result = evaluate_single_sample(
                model=model,
                processor=processor,
                summary_text=summary_text,
                images=images,
                prompts=prompts,
                multi_image_mode=multi_image_mode,
                max_new_tokens=max_new_tokens,
                include_reasoning=include_reasoning
            )
        except torch.cuda.OutOfMemoryError as e:
            # CUDA OOM - this is serious, fail fast
            print(f"\n❌ CUDA OUT OF MEMORY at row {idx} (ID: {row_id})")
            print(f"   Error: {e}")
            print(f"\n💡 Solutions:")
            print(f"   1. Enable 4-bit quantization: --use_4bit")
            print(f"   2. Use a smaller model (e.g., llava-hf/llava-1.5-7b-hf)")
            print(f"   3. Reduce batch size or image count")
            print(f"\n   Saving partial results before exit...")
            
            # Save partial results
            if results:
                partial_df = pd.DataFrame(results)
                partial_output = output_path.replace('.csv', '_partial.csv')
                partial_df.to_csv(partial_output, index=False)
                print(f"   💾 Partial results saved to: {partial_output}")
            
            # Clear cache and exit
            torch.cuda.empty_cache()
            gc.collect()
            sys.exit(1)
            
        except Exception as e:
            print(f"\n  ⚠️ Error processing row {idx} (ID: {row_id}): {e}")
            result = {
                "score": None,
                "score_normalized": None,
                "reasoning": f"Error: {str(e)}",
                "num_images": len(images),
                "mode": multi_image_mode
            }
        
        # Build result row
        result_row = {
            id_col: row_id,
            'num_images': result['num_images'],
            'num_images_loaded': len(images),
            'relevance_score': result['score'],
            'relevance_score_normalized': result['score_normalized'],
            'multi_image_mode': result['mode']
        }
        
        if include_reasoning:
            result_row['reasoning'] = result.get('reasoning', '')
        
        if result['mode'] == 'individual' and 'individual_scores' in result:
            result_row['individual_scores'] = str(result.get('individual_scores', []))
            result_row['score_raw_avg'] = result.get('score_raw_avg')
        
        results.append(result_row)
        
        # Clear GPU cache periodically
        if (idx + 1) % 10 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    # Close LMDB
    lmdb_env.close()
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Save results
    output_path = args.output
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results_df.to_csv(output_path, index=False)
    
    # Display summary
    print(f"\n" + "=" * 60)
    print(f"  Evaluation Summary")
    print("=" * 60)
    print(f"   Total rows processed: {len(results)}")
    
    # Statistics
    valid_scores = results_df[results_df['relevance_score'].notna()]['relevance_score']
    if len(valid_scores) > 0:
        print(f"   Rows with valid scores: {len(valid_scores)}")
        print(f"\n   Statistics:")
        print(f"      Mean score: {valid_scores.mean():.2f}")
        print(f"      Std dev: {valid_scores.std():.2f}")
        print(f"      Min: {valid_scores.min():.0f}")
        print(f"      Max: {valid_scores.max():.0f}")
        
        # Score distribution
        print(f"\n   Score Distribution:")
        for score in range(1, 6):
            count = (valid_scores == score).sum()
            pct = count / len(valid_scores) * 100
            print(f"      Score {score}: {count} ({pct:.1f}%)")
    else:
        print(f"   ⚠️ No valid scores obtained")
    
    print(f"\n   Results saved to: {output_path}")
    print("\n✅ Batch evaluation completed successfully!")
    
    # Cleanup
    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Image-Text Relevance Evaluation using MLLM-as-Judge (LLaVA)",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Test single command
    test_parser = subparsers.add_parser('test-single', help='Test on a single example')
    test_parser.add_argument('--input', required=True, help='Path to input CSV file')
    test_parser.add_argument('--row_index', type=int, default=0, help='Row index to test')
    test_parser.add_argument('--config', default='configurations.json', help='Configuration file')
    test_parser.add_argument('--device', default='auto', help='Device: auto, cuda, or cpu')
    test_parser.add_argument('--use_4bit', action='store_true', help='Use 4-bit quantization to reduce memory')
    test_parser.add_argument('--use_flash_attention', action='store_true', help='Use Flash Attention 2')
    
    # Batch evaluation command
    batch_parser = subparsers.add_parser('evaluate-batch', help='Run batch evaluation')
    batch_parser.add_argument('--input', required=True, help='Path to input CSV file')
    batch_parser.add_argument('--output', required=True, help='Path to output CSV file')
    batch_parser.add_argument('--config', default='configurations.json', help='Configuration file')
    batch_parser.add_argument('--max_rows', type=int, help='Maximum rows to process')
    batch_parser.add_argument('--skip_rows', type=int, default=0, help='Rows to skip')
    batch_parser.add_argument('--device', default='auto', help='Device: auto, cuda, or cpu')
    batch_parser.add_argument('--use_4bit', action='store_true', help='Use 4-bit quantization to reduce memory')
    batch_parser.add_argument('--use_flash_attention', action='store_true', help='Use Flash Attention 2')
    
    args = parser.parse_args()
    
    if args.command == 'test-single':
        test_single(args)
    elif args.command == 'evaluate-batch':
        evaluate_batch(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()

