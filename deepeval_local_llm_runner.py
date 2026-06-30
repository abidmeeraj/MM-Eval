#!/usr/bin/env python3
"""
DeepEval G-Eval with Open-Source LLMs (Local Inference)

This script uses DeepEval's GEval class with custom local LLM models from
HuggingFace. The implementation uses deterministic generation (temperature=0,
greedy decoding) to ensure reproducible evaluation scores across runs.

Key Features:
  - Deterministic and reproducible results (temperature=0, greedy decoding)
  - Automatic evaluation step generation via Chain-of-Thought
  - Support for relevance, coherence, fluency, consistency, and overall metrics
  - Batch processing with progress tracking

Usage:
  # Step 1: Test with single example
  python deepeval_local_llm_runner.py test-single \
    --input your_data.csv \
    --row_index 0 \
    --model "meta-llama/Llama-2-7b-chat-hf"

  # Step 2: Run full evaluation on dataset
  python deepeval_local_llm_runner.py evaluate-batch \
    --input your_data.csv \
    --output evaluation_results.csv \
    --model "meta-llama/Llama-2-7b-chat-hf"

  # Step 3: Run with GPU optimization
  python deepeval_local_llm_runner.py evaluate-batch \
    --input your_data.csv \
    --output evaluation_results.csv \
    --model "meta-llama/Llama-2-7b-chat-hf" \
    --batch_size 4 \
    --max_length 512

Supported Models:
  - "meta-llama/Llama-2-7b-chat-hf" (Meta Llama 2 7B - requires HF access)
  - "meta-llama/Llama-2-13b-chat-hf" (Meta Llama 2 13B - larger, better quality)
  - "mistralai/Mistral-7B-Instruct-v0.1" (Mistral 7B - recommended, no restrictions)
  - "mistralai/Mistral-7B-Instruct-v0.3" (Mistral 7B latest)
  - "microsoft/Phi-3-mini-4k-instruct" (Microsoft Phi 3 Mini - fast)
  - "NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO" (Excellent quality, 47B params)
"""

import argparse
import csv
import json
import math
import os
import sys
import random
import numpy as np
import torch
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional
from tqdm import tqdm
from datetime import datetime

# Disable DeepEval telemetry before importing deepeval
os.environ['DEEPEVAL_TELEMETRY_OPT_OUT'] = 'YES'
os.environ['POSTHOG_DISABLED'] = '1'

# ============================================================================
# REPRODUCIBILITY / DETERMINISM SETTINGS
# ============================================================================
# These settings help ensure reproducible results across runs. Note that
# 100% determinism is challenging on GPUs due to floating-point non-associativity
# and batch-size-dependent kernel behaviors. However, these settings significantly
# reduce variance.
#
# Reference: https://pytorch.org/docs/stable/notes/randomness.html
# ============================================================================

DEFAULT_SEED = 42

def set_deterministic_mode(seed: int = DEFAULT_SEED, warn_only: bool = True):
    """
    Configure PyTorch for maximum reproducibility.
    
    Args:
        seed: Random seed for all RNGs (default: 42)
        warn_only: If True, use deterministic algorithms but only warn (don't error)
                   if a non-deterministic op is used. Set to False for strict mode.
    
    Note:
        Even with these settings, slight numerical differences may occur due to:
        - Floating-point non-associativity in parallel GPU operations
        - Batch-size-dependent kernel selection (batch invariance)
        - Different GPU hardware or driver versions
        
        For truly deterministic results, consider running on CPU (much slower).
    """
    # 1. Set Python's random seed
    random.seed(seed)
    
    # 2. Set NumPy's random seed
    np.random.seed(seed)
    
    # 3. Set PyTorch's random seeds for CPU and CUDA
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU setups
    
    # 4. Configure cuDNN for determinism (disable benchmarking)
    # Benchmarking can select different algorithms on different runs
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    
    # 5. Use deterministic algorithms where possible
    # Setting warn_only=True allows the program to continue with a warning
    # if a non-deterministic operation is encountered
    try:
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
    except TypeError:
        # Older PyTorch versions don't have warn_only parameter
        torch.use_deterministic_algorithms(True)
    
    # 6. Set CUBLAS workspace config for deterministic matrix multiplications
    # This is required for full determinism with CUDA >= 10.2
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    
    print(f"🔒 Deterministic mode enabled (seed={seed})")
    print(f"   - Random/NumPy/PyTorch seeds set")
    print(f"   - cuDNN benchmarking disabled, deterministic mode enabled")
    print(f"   - CUBLAS_WORKSPACE_CONFIG set for deterministic matmuls")

try:
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams
    from deepeval.models.base_model import DeepEvalBaseLLM
except ImportError:
    print("ERROR: deepeval not installed. Run: pip install deepeval", file=sys.stderr)
    sys.exit(1)

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
except ImportError:
    print("ERROR: transformers not installed. Run: pip install transformers", file=sys.stderr)
    sys.exit(1)

# G-Eval criteria - using EXACT prompts from the official G-Eval paper (Liu et al., 2023)
# Source: https://github.com/nlpyang/geval/tree/main/prompts/summeval
#
# METHODOLOGY NOTE:
# This implementation uses deterministic generation (temperature=0, greedy decoding) instead of
# the paper's probability-weighted scoring (temperature=2, n=20 samples). This trade-off provides:
# - Reproducible results across runs (important for research)
# - Faster evaluation (1 generation vs 20)
# - Compatibility with open-source models that may not support log probabilities
#
# The paper's 4th dimension (Consistency/factual alignment) is handled separately by OpenFactScore.
# See docs/MMEval_Guide.md for full methodology documentation.
#
CRITERIA = {
    # Relevance (1-5): From rel_detailed.txt
    # https://github.com/nlpyang/geval/blob/main/prompts/summeval/rel_detailed.txt
    "relevance": "Relevance (1-5) - selection of important content from the source. The summary should include only important information from the source document. Annotators were instructed to penalize summaries which contained redundancies and excess information.",
    
    # Coherence (1-5): From coh_detailed.txt
    # https://github.com/nlpyang/geval/blob/main/prompts/summeval/coh_detailed.txt
    "coherence": "Coherence (1-5) - the collective quality of all sentences. We align this dimension with the DUC quality question of structure and coherence whereby \"the summary should be well-structured and well-organized. The summary should not just be a heap of related information, but should build from sentence to a coherent body of information about a topic.\"",
    
    # Fluency (1-3): From flu_detailed.txt
    # https://github.com/nlpyang/geval/blob/main/prompts/summeval/flu_detailed.txt
    "fluency": "Fluency (1-3): the quality of the summary in terms of grammar, spelling, punctuation, word choice, and sentence structure. 1: Poor - The summary has many errors that make it hard to understand or sound unnatural. 2: Fair - The summary has some errors that affect the clarity or smoothness of the text, but the main points are still comprehensible. 3: Good - The summary has few or no errors and is easy to read and follow.",
}

# Parameter mappings for each dimension (what test case params are needed)
# Aligned with DeepEval's best practices and G-Eval paper recommendations
PARAM_MAPPINGS = {
    "relevance": [LLMTestCaseParams.EXPECTED_OUTPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    "coherence": [LLMTestCaseParams.ACTUAL_OUTPUT],  # Reference-free
    "fluency": [LLMTestCaseParams.ACTUAL_OUTPUT],    # Reference-free
}


def load_model_config(config_file: str = "configurations.json") -> Dict[str, Any]:
    """
    Load model configurations and column mappings from the configurations.json file.
    
    Args:
        config_file: Path to the configuration file
        
    Returns:
        Dictionary with model names and column mappings for different tasks
    """
    # Default column mappings (expected internal column names -> default CSV column names)
    default_columns = {
        "id": "id",
        "source_text": "original_text",
        "system_summary": "system_summary",
        "reference_summary": "reference_summary",
        "selected_images": "selected_images"
    }
    
    if not os.path.exists(config_file):
        print(f"⚠️  Configuration file not found: {config_file}")
        print(f"   Using default model configurations")
        return {
            "g_eval": "mistralai/Mistral-7B-Instruct-v0.3",
            "columns": default_columns
        }
    
    try:
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        models = config.get('models', {})
        evaluation = config.get('evaluation', {})
        
        # Extract column mappings from config, with defaults
        columns_config = evaluation.get('columns', {})
        column_mappings = {
            "id": columns_config.get('id', default_columns['id']),
            "source_text": columns_config.get('source_text', default_columns['source_text']),
            "system_summary": columns_config.get('system_summary', default_columns['system_summary']),
            "reference_summary": columns_config.get('reference_summary', default_columns['reference_summary']),
            "selected_images": columns_config.get('selected_images', default_columns['selected_images'])
        }
        
        # Extract model names with defaults
        model_config = {
            "g_eval": models.get('g_eval', 'mistralai/Mistral-7B-Instruct-v0.3'),
            "columns": column_mappings
        }
        
        print(f"✅ Loaded model configurations from {config_file}")
        print(f"   G-Eval model: {model_config['g_eval']}")
        print(f"   Column mappings: id={column_mappings['id']}, source_text={column_mappings['source_text']}, system_summary={column_mappings['system_summary']}")
        
        return model_config
        
    except Exception as e:
        print(f"⚠️  Error reading config file: {e}")
        print(f"   Using default model configurations")
        return {
            "g_eval": "mistralai/Mistral-7B-Instruct-v0.3",
            "columns": default_columns
        }


class CustomLLM(DeepEvalBaseLLM):
    """
    Custom LLM wrapper for DeepEval that uses local HuggingFace models.
    
    Uses deterministic generation (temperature=0, do_sample=False) to ensure
    reproducible G-Eval scores across runs. This is necessary because DeepEval's
    probability-weighted scoring has bugs with custom models (evaluation_cost=None
    issue), so we rely on greedy decoding instead.
    """
    
    def __init__(self, model_name: str, device: str = None, max_length: int = 1024):
        """
        Initialize custom LLM for DeepEval.
        
        Args:
            model_name: HuggingFace model ID
            device: "cuda" or "cpu" (auto-detected if None)
            max_length: Maximum output length
        """
        self.model_name = model_name
        self.max_length = max_length
        
        # Auto-detect device
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\n🔧 Device: {self.device}")
        if self.device == "cpu":
            print("  ⚠️  Running on CPU (slower but works without GPU)")
        else:
            print("  ⚡ GPU detected - using CUDA acceleration")
        
        print(f"\n📦 Loading model: {model_name}")
        print(f"  Device: {self.device}")
        print(f"  Generation mode: Deterministic (temperature=0, greedy decoding)")
        
        # Load tokenizer with proper max length for Mistral/Llama models
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, 
            trust_remote_code=True,
            model_max_length=8192  # Mistral supports 32K, but 8K is safe for G-Eval
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print(f"  Tokenizer max length: {self.tokenizer.model_max_length}")
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=True,
            output_attentions=False,
            output_hidden_states=False
        )
        
        if self.device == "cpu":
            self.model = self.model.to(self.device)
        
        self.model.eval()
        print(f"✅ Model loaded successfully!")
        print(f"  🎯 Deterministic scoring: ENABLED (reproducible results)")
    
    def load_model(self):
        """Required by DeepEvalBaseLLM - model is already loaded in __init__."""
        return self.model
    
    def generate(self, prompt: str, schema: Optional[Dict] = None):
        """
        Generate text using the local LLM with deterministic settings.
        Required by DeepEvalBaseLLM interface.
        
        Uses temperature=0 and do_sample=False for reproducible results across runs.
        This ensures consistent G-Eval scores without relying on probability-weighted
        scoring (which requires generate_raw_response that has bugs in DeepEval for
        custom models).
        
        Args:
            prompt: Input prompt
            schema: Optional Pydantic schema for structured output
            
        Returns:
            If schema provided: Pydantic model instance
            Otherwise: Generated text string
        """
        try:
            # Add JSON instruction if schema is expected
            if schema is not None:
                prompt = prompt + "\n\nIMPORTANT: Return ONLY valid JSON, no other text."
            
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=min(self.max_length, 2048),  # Cap at 2048 for safety
                    do_sample=False,  # Greedy decoding - always pick the most likely token
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            
            # Decode and extract only the new tokens (not the input)
            response = self.tokenizer.decode(
                outputs[0][len(inputs['input_ids'][0]):],
                skip_special_tokens=True
            ).strip()
            
            # If schema is provided, parse JSON and return Pydantic model
            if schema is not None:
                import json
                import re
                
                # Try to extract JSON from response
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    json_str = json_match.group(0)
                else:
                    json_str = response
                
                # Fix common JSON issues from LLM output
                # 1. Fix invalid escape sequences (Python-style \' to ')
                json_str = json_str.replace("\\'", "'")
                json_str = json_str.replace("\\`", "`")
                # 2. Fix unescaped newlines inside strings
                json_str = re.sub(r'(?<!\\)\n', ' ', json_str)
                # 3. Remove control characters
                json_str = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', json_str)
                
                # Try to fix truncated JSON by adding closing braces
                if json_str and not json_str.rstrip().endswith('}'):
                    # Count opening and closing braces
                    open_braces = json_str.count('{')
                    close_braces = json_str.count('}')
                    open_brackets = json_str.count('[')
                    close_brackets = json_str.count(']')
                    
                    # Add missing closing brackets and braces
                    json_str = json_str.rstrip().rstrip(',')  # Remove trailing commas
                    # Also close any open strings
                    if json_str.count('"') % 2 == 1:
                        json_str += '"'
                    json_str += ']' * (open_brackets - close_brackets)
                    json_str += '}' * (open_braces - close_braces)
                
                # Parse JSON
                try:
                    data = json.loads(json_str)
                    # Return Pydantic model instance
                    return schema(**data)
                except (json.JSONDecodeError, Exception) as e:
                    print(f"⚠️ Failed to parse JSON response: {e}")
                    print(f"Response was: {response[:300]}")
                    # Try to salvage partial data - extract score and reason manually
                    try:
                        # Try to extract score directly from text
                        score_match = re.search(r'"score"\s*:\s*([0-9]*\.?[0-9]+)', response)
                        reason_match = re.search(r'"reason"\s*:\s*"([^"]*)', response)
                        
                        if score_match:
                            score = float(score_match.group(1))
                            reason = reason_match.group(1) if reason_match else "Score extracted from malformed response"
                            # Normalize score to 0-1 if needed
                            if score > 1:
                                score = score / 10.0 if score <= 10 else score / 100.0
                            return schema(score=min(max(score, 0.0), 1.0), reason=reason)
                        
                        # Try to extract steps for GEvalSteps schema
                        if '"steps"' in response:
                            steps_match = re.search(r'"steps"\s*:\s*\[(.*?)\]', response, re.DOTALL)
                            if not steps_match:
                                steps_match = re.search(r'"steps"\s*:\s*\[(.*)', response, re.DOTALL)
                            if steps_match:
                                steps_content = steps_match.group(1).rstrip().rstrip(',')
                                # Fix escapes in steps content too
                                steps_content = steps_content.replace("\\'", "'")
                                partial_json = '{"steps":[' + steps_content + ']}'
                                partial_json = re.sub(r'(?<!\\)\n', ' ', partial_json)
                                if partial_json.count('"') % 2 == 1:
                                    partial_json = partial_json.rstrip() + '"]}'
                                data = json.loads(partial_json)
                                return schema(**data)
                    except Exception as salvage_error:
                        print(f"   Could not salvage data: {salvage_error}")
                    
                    # Return a default instance as last resort
                    return schema()
            
            return response
        
        except Exception as e:
            print(f"❌ Error generating response: {e}")
            if schema is not None:
                return schema()
            return ""
    
    async def a_generate(self, prompt: str, schema: Optional[Dict] = None):
        """Async version of generate (calls sync version for simplicity)."""
        return self.generate(prompt, schema)
    
    # NOTE: We intentionally do NOT implement generate_raw_response() here.
    # 
    # While the official G-Eval paper uses token probability-weighted scoring,
    # DeepEval's current implementation has a bug where it sets evaluation_cost=None
    # for custom models but then tries to call self._accrue_cost(cost) which fails
    # with "unsupported operand type(s) for +=: 'NoneType' and 'float'".
    #
    # Until DeepEval fixes this, we use deterministic generation (temperature=0,
    # do_sample=False) in the regular generate() method to ensure reproducible results.
    # This approach still provides consistent evaluation scores across runs.
    
    def get_model_name(self) -> str:
        """Return the model name."""
        return self.model_name


def load_csv_data(csv_path: str, column_mappings: Dict[str, str] = None) -> List[Dict]:
    """
    Load and validate CSV data with configurable column mappings.
    
    Args:
        csv_path: Path to the CSV file
        column_mappings: Dictionary mapping internal names to CSV column names.
                        Keys: 'id', 'source_text', 'system_summary', 'reference_summary'
                        Values: actual column names in the CSV file
    
    Returns:
        List of dictionaries with standardized column names
    """
    if not os.path.exists(csv_path):
        print(f"ERROR: CSV file not found: {csv_path}", file=sys.stderr)
        sys.exit(1)
    
    # Default column mappings if not provided
    if column_mappings is None:
        column_mappings = {
            "id": "id",
            "source_text": "original_text",
            "system_summary": "system_summary",
            "reference_summary": "reference_summary"
        }
    
    try:
        df = pd.read_csv(csv_path)
        
        # Build rename map: CSV column name -> internal standardized name
        # Internal names used throughout the code: id, original_text, system_summary, reference_summary
        internal_names = {
            "id": "id",
            "source_text": "original_text",  # Maps to internal 'original_text'
            "system_summary": "system_summary",
            "reference_summary": "reference_summary"
        }
        
        rename_map = {}
        missing_cols = []
        
        for config_key, internal_name in internal_names.items():
            csv_col = column_mappings.get(config_key, internal_name)
            
            if csv_col in df.columns:
                # Found the column - rename to internal name if different
                if csv_col != internal_name:
                    rename_map[csv_col] = internal_name
            else:
                # Try case-insensitive match
                col_lower = {c.lower(): c for c in df.columns}
                if csv_col.lower() in col_lower:
                    actual_col = col_lower[csv_col.lower()]
                    if actual_col != internal_name:
                        rename_map[actual_col] = internal_name
                else:
                    missing_cols.append(f"{internal_name} (configured as '{csv_col}')")
        
        if missing_cols:
            print(f"ERROR: Missing required columns: {missing_cols}", file=sys.stderr)
            print(f"Available columns: {list(df.columns)}", file=sys.stderr)
            print(f"Column mappings from config: {column_mappings}", file=sys.stderr)
            sys.exit(1)
        
        # Apply column renames to standardize names
        if rename_map:
            df = df.rename(columns=rename_map)
            print(f"   Renamed columns: {rename_map}")
        
        print(f"✅ Loaded {len(df)} rows from {csv_path}")
        return df.to_dict('records')
        
    except Exception as e:
        print(f"ERROR loading CSV: {e}", file=sys.stderr)
        sys.exit(1)


def create_geval_metrics(custom_llm: CustomLLM) -> Dict[str, GEval]:
    """
    Create GEval metrics for all 5 dimensions using DeepEval's official implementation.
    This properly follows the G-Eval paper's algorithm.
    """
    metrics = {}
    
    for dimension, criteria in CRITERIA.items():
        metrics[dimension] = GEval(
            name=dimension.title(),
            criteria=criteria,
            evaluation_params=PARAM_MAPPINGS[dimension],
            model=custom_llm,
            threshold=0.5,
            async_mode=False,  # Disable async for simplicity
            verbose_mode=False  # Set to True for debugging
        )
    
    return metrics


def evaluate_single_example(custom_llm: CustomLLM, csv_path: str, row_index: int = 0,
                           column_mappings: Dict[str, str] = None) -> Dict:
    """Evaluate a single example using DeepEval's GEval."""
    print(f"\n🧪 Testing single example (row {row_index})...")
    
    data = load_csv_data(csv_path, column_mappings)
    
    if row_index >= len(data):
        print(f"ERROR: Row index {row_index} out of range (0-{len(data)-1})", file=sys.stderr)
        sys.exit(1)
    
    row = data[row_index]
    print(f"Testing row ID: {row['id']}")
    
    # Create test case
    test_case = LLMTestCase(
        input=row["original_text"],
        actual_output=row["system_summary"],
        expected_output=row["reference_summary"]
    )
    
    print("\n📊 Running G-Eval on all dimensions...\n")
    
    # Create metrics
    metrics = create_geval_metrics(custom_llm)
    
    results = {}
    for dimension, metric in metrics.items():
        print(f"🔍 Evaluating {dimension}...")
        
        try:
            # Measure using DeepEval's GEval (this handles everything automatically)
            metric.measure(test_case)
            
            results[dimension] = {
                'score': metric.score,
                'reason': metric.reason,
                'success': metric.is_successful()
            }
            
            print(f"✅ {dimension.title()} score: {metric.score:.3f}")
            print(f"   Success: {metric.is_successful()}")
            print(f"   Reason: {metric.reason[:150]}...\n" if len(metric.reason) > 150 else f"   Reason: {metric.reason}\n")
            
        except Exception as e:
            print(f"❌ Error evaluating {dimension}: {e}\n")
            results[dimension] = {
                'score': 0.0,
                'reason': f"Error: {str(e)}",
                'success': False
            }
    
    # Calculate overall score
    valid_scores = [results[k]['score'] for k in results.keys() if isinstance(results[k].get('score'), (int, float))]
    overall = sum(valid_scores) / len(valid_scores) if valid_scores else 0.0
    
    print(f"\n{'='*60}")
    print(f"📋 Final Results for row {row['id']}:")
    print(f"{'='*60}")
    for dim, result in results.items():
        status = "✓" if result.get('success', False) else "✗"
        score = result.get('score', 0.0)
        print(f"{dim.title():<18}: {score:.3f} {status}")
    print(f"{'Overall':<18}: {overall:.3f}")
    print(f"{'='*60}\n")
    
    return results


def evaluate_batch(custom_llm: CustomLLM, csv_path: str, output_csv: str, 
                   skip_rows: int = 0, max_rows: int = None,
                   column_mappings: Dict[str, str] = None):
    """Evaluate entire batch using DeepEval's GEval."""
    print(f"\n📊 Batch Evaluation Mode")
    print(f"  Input: {csv_path}")
    print(f"  Output: {output_csv}")
    if max_rows:
        print(f"  Max rows: {max_rows}")
    
    # Load data with column mappings
    data = load_csv_data(csv_path, column_mappings)
    
    if max_rows:
        data = data[:max_rows]
    
    if skip_rows > 0:
        data = data[skip_rows:]
    
    # G-Eval evaluates 3 dimensions: relevance, coherence, fluency
    metric_count = 3
    print(f"\nProcessing {len(data)} summaries × {metric_count} metrics = {len(data) * metric_count} total evaluations\n")
    
    # Create metrics once (reusable)
    metrics = create_geval_metrics(custom_llm)
    dimensions = list(metrics.keys())
    
    # Results storage
    all_results = []
    
    # Progress bar
    pbar = tqdm(total=len(data), desc="Processing", unit="summary")
    
    for row_idx, row in enumerate(data):
        row_results = {
            'id': row['id'],
            'timestamp': datetime.now().isoformat()
        }
        
        # Handle NaN/missing values - convert to empty string or skip
        original_text = row.get("original_text", "")
        system_summary = row.get("system_summary", "")
        reference_summary = row.get("reference_summary", "")
        
        # Check for NaN values (pandas NaN)
        if isinstance(original_text, float) and math.isnan(original_text):
            original_text = ""
        if isinstance(system_summary, float) and math.isnan(system_summary):
            system_summary = ""
        if isinstance(reference_summary, float) and math.isnan(reference_summary):
            reference_summary = ""
        
        # Convert to string to be safe
        original_text = str(original_text) if original_text else ""
        system_summary = str(system_summary) if system_summary else ""
        reference_summary = str(reference_summary) if reference_summary else ""
        
        # Skip rows with missing essential data
        if not system_summary.strip():
            print(f"\n⚠️ Skipping row {row['id']}: missing system_summary")
            pbar.update(1)
            continue
        
        # Create test case
        test_case = LLMTestCase(
            input=original_text,
            actual_output=system_summary,
            expected_output=reference_summary if reference_summary.strip() else system_summary  # Fallback if no reference
        )
        
        # Evaluate each dimension using DeepEval
        scores = []
        for dimension in dimensions:
            try:
                metric = metrics[dimension]
                metric.measure(test_case)
                
                row_results[f'{dimension}_score'] = round(metric.score, 3)
                row_results[f'{dimension}_reason'] = metric.reason
                row_results[f'{dimension}_success'] = metric.is_successful()
                scores.append(metric.score)
                
            except Exception as e:
                print(f"\n❌ Error evaluating {dimension} for row {row['id']}: {e}")
                row_results[f'{dimension}_score'] = 0.0
                row_results[f'{dimension}_reason'] = f"Error: {str(e)}"
                row_results[f'{dimension}_success'] = False
                scores.append(0.0)
        
        # Calculate overall
        row_results['overall_score'] = round(sum(scores) / len(scores), 3) if scores else 0.0
        all_results.append(row_results)
        
        pbar.update(1)
    
    pbar.close()
    
    # Save results
    df = pd.DataFrame(all_results)
    df.to_csv(output_csv, index=False)
    
    print(f"\n✅ Evaluation complete!")
    print(f"📊 Results saved to: {output_csv}")
    print(f"\n📈 Score Statistics:")
    print(f"{'='*40}")
    
    score_cols = [col for col in df.columns if col.endswith('_score')]
    for col in score_cols:
        mean_score = df[col].mean()
        std_score = df[col].std()
        print(f"{col:<20}: {mean_score:.3f} ± {std_score:.3f}")
    
    print(f"{'='*40}")


def main():
    parser = argparse.ArgumentParser(
        description="DeepEval G-Eval with Open-Source LLMs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test with single example (uses model from configurations.json)
  python deepeval_local_llm_runner.py test-single --input data.csv --row_index 0

  # Evaluate full dataset (uses model from configurations.json)
  python deepeval_local_llm_runner.py evaluate-batch --input data.csv --output results.csv

  # Override model from command line
  python deepeval_local_llm_runner.py evaluate-batch --input data.csv --output results.csv \\
    --model "mistralai/Mistral-7B-Instruct-v0.3"
    
  # Specify custom config file
  python deepeval_local_llm_runner.py evaluate-batch --input data.csv --output results.csv \\
    --config my_config.json
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Test single example
    test_parser = subparsers.add_parser("test-single", help="Test single example")
    test_parser.add_argument("--input", required=True, help="Input CSV file")
    test_parser.add_argument("--row_index", type=int, default=0, help="Row index to test (default: 0)")
    test_parser.add_argument("--model", default=None, 
                            help="HuggingFace model ID (default: read from configurations.json)")
    test_parser.add_argument("--config", default="configurations.json",
                            help="Configuration file path (default: configurations.json)")
    test_parser.add_argument("--max_length", type=int, default=1024, help="Maximum output length")
    test_parser.add_argument("--seed", type=int, default=DEFAULT_SEED, 
                            help=f"Random seed for reproducibility (default: {DEFAULT_SEED})")
    
    # Evaluate batch
    eval_parser = subparsers.add_parser("evaluate-batch", help="Evaluate entire batch")
    eval_parser.add_argument("--input", required=True, help="Input CSV file")
    eval_parser.add_argument("--output", required=True, help="Output CSV file")
    eval_parser.add_argument("--model", default=None,
                            help="HuggingFace model ID (default: read from configurations.json)")
    eval_parser.add_argument("--config", default="configurations.json",
                            help="Configuration file path (default: configurations.json)")
    eval_parser.add_argument("--max_length", type=int, default=1024, help="Maximum output length")
    eval_parser.add_argument("--skip_rows", type=int, default=0, help="Skip first N rows")
    eval_parser.add_argument("--max_rows", type=int, default=None, help="Maximum rows to process")
    eval_parser.add_argument("--seed", type=int, default=DEFAULT_SEED, 
                            help=f"Random seed for reproducibility (default: {DEFAULT_SEED})")
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Initialize custom LLM for DeepEval
    print(f"\n{'='*70}")
    print(f"DeepEval G-Eval with Open-Source LLMs")
    print(f"{'='*70}")
    
    # Enable deterministic mode for reproducibility BEFORE loading model
    set_deterministic_mode(seed=args.seed)
    
    print(f"\n📖 Using DeepEval GEval with deterministic generation")
    print(f"   - Automatic evaluation step generation (Chain-of-Thought)")
    print(f"   - Deterministic scoring (temperature=0, greedy decoding)")
    print(f"   - Reproducible results across runs\n")
    
    # Load model configuration
    model_config = load_model_config(args.config)
    
    # Use model from command line if provided, otherwise use from config
    model_name = args.model if args.model else model_config['g_eval']
    
    print(f"\n🤖 Model Selection:")
    if args.model:
        print(f"   Using model from command line: {model_name}")
    else:
        print(f"   Using model from config file: {model_name}")
    print()
    
    custom_llm = CustomLLM(
        model_name=model_name,
        max_length=args.max_length
    )
    
    # Get column mappings from config
    column_mappings = model_config.get('columns', None)
    
    if args.command == "test-single":
        evaluate_single_example(
            custom_llm, 
            args.input, 
            args.row_index,
            column_mappings=column_mappings
        )
        
    elif args.command == "evaluate-batch":
        evaluate_batch(
            custom_llm, 
            args.input, 
            args.output, 
            args.skip_rows, 
            args.max_rows,
            column_mappings=column_mappings
        )


if __name__ == "__main__":
    main()
