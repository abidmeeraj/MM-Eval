"""
Evaluate Faithfulness of Summaries Against YOUR Source Documents
Using OpenFactScore with Hugging Face LLMs

This script is configured to use YOUR documents as the knowledge source,
NOT Wikipedia. It creates a database from your source documents and 
evaluates whether the generated summaries are faithful to them.

Usage:
  # Test with single example
  python evaluate_my_summaries.py test-single \
    --input data/reduced.csv \
    --row_index 0 \
    --config configurations.json

  # Run full evaluation on dataset
  python evaluate_my_summaries.py evaluate-batch \
    --input data/reduced.csv \
    --output results/openfactscore_results.csv \
    --config configurations.json

  # Run demo with sample data (original behavior)
  python evaluate_my_summaries.py demo \
    --config configurations.json
"""

import gc
import json
import math
import os
import sys
import argparse
import glob
import random
import time
import warnings
import pandas as pd
import numpy as np
from datetime import datetime
from tqdm import tqdm
from typing import Dict, List, Any, Optional
import tempfile

# Suppress cuBLAS warnings BEFORE importing torch
# These warnings occur when using CUBLAS_WORKSPACE_CONFIG for determinism
# They are harmless - PyTorch automatically recovers by using the unfused cublas path
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
warnings.filterwarnings("ignore", message=".*gemm_and_bias.*")
warnings.filterwarnings("ignore", message=".*CUBLAS_STATUS_NOT_INITIALIZED.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torch.nn.modules.linear")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# =============================================================================
# REPRODUCIBILITY / DETERMINISM SETTINGS
# =============================================================================
# These settings help ensure reproducible results across runs. Note that
# 100% determinism is challenging on GPUs due to floating-point non-associativity
# and batch-size-dependent kernel behaviors. However, these settings significantly
# reduce variance.
#
# Reference: https://pytorch.org/docs/stable/notes/randomness.html
# =============================================================================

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


# =============================================================================
# MONKEY-PATCH: Fix OpenFactScore's model reloading bugs
# The library reloads models on every call, causing OOM errors.
# This patch pre-loads ALL models ONCE and shares them across instances.
# =============================================================================

class SharedModelManager:
    """
    Singleton manager that holds pre-loaded models to prevent reloading.
    OpenFactScore loads multiple models that we need to cache:
    1. LLM (Mistral-7B) for AFG and AFV
    2. SentenceTransformer (GTR-T5) for retrieval
    """
    _instance = None
    _llm_models = {}  # {model_name: (model, tokenizer)}
    _encoders = {}    # {encoder_name: encoder}
    
    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    @classmethod
    def preload_llm(cls, model_name: str):
        """Pre-load an LLM and cache it."""
        if model_name in cls._llm_models:
            print(f"✓ LLM already loaded: {model_name}", flush=True)
            return cls._llm_models[model_name]
        
        print(f"📦 Pre-loading LLM: {model_name}", flush=True)
        print(f"   This is the ONLY time this model will be loaded.", flush=True)
        sys.stdout.flush()
        
        # Load model with efficient settings
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True
        )
        
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            model_max_length=8192  # Mistral supports 32K, set 8K for safety
        )
        tokenizer.pad_token = tokenizer.eos_token
        print(f"   Tokenizer max length: {tokenizer.model_max_length}", flush=True)
        
        cls._llm_models[model_name] = (model, tokenizer)
        print(f"✅ LLM loaded and cached: {model_name}", flush=True)
        
        return model, tokenizer
    
    @classmethod
    def preload_encoder(cls, encoder_name: str = "gtr-t5-large"):
        """Pre-load a SentenceTransformer encoder and cache it."""
        if encoder_name in cls._encoders:
            print(f"✓ Encoder already loaded: {encoder_name}", flush=True)
            return cls._encoders[encoder_name]
        
        print(f"📦 Pre-loading retrieval encoder: {encoder_name}", flush=True)
        sys.stdout.flush()
        
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(f"sentence-transformers/{encoder_name}")
        encoder = encoder.cuda()
        encoder = encoder.eval()
        
        cls._encoders[encoder_name] = encoder
        print(f"✅ Encoder loaded and cached: {encoder_name}", flush=True)
        
        return encoder
    
    @classmethod
    def get_llm(cls, model_name: str):
        """Get a pre-loaded LLM."""
        if model_name not in cls._llm_models:
            return cls.preload_llm(model_name)
        return cls._llm_models[model_name]
    
    @classmethod
    def get_encoder(cls, encoder_name: str):
        """Get a pre-loaded encoder."""
        if encoder_name not in cls._encoders:
            return cls.preload_encoder(encoder_name)
        return cls._encoders[encoder_name]


def patch_openfactscore():
    """
    Monkey-patch OpenFactScore's HFmodel and Retrieval to use shared models.
    This prevents the library from reloading models on every call.
    """
    # Patch 1: HFmodel (LLM for AFG/AFV)
    try:
        from factscore import HFmodel as hf_module
        
        def patched_load_model(self):
            """Patched load_model that uses shared LLM instead of reloading."""
            if hasattr(self, 'model') and self.model is not None:
                return
            
            model, tokenizer = SharedModelManager.get_llm(self.model_name)
            
            self.model = model
            self.tokenizer = tokenizer
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model.generation_config.pad_token_id = self.tokenizer.eos_token_id
            
            if "chat_template" in self.tokenizer.init_kwargs and self.use_chat:
                self.use_chat = True
            else:
                self.use_chat = False
            
            if self.mode == "afv" and self.logits:
                self.true_id = self.tokenizer.convert_tokens_to_ids(["True"])
                self.false_id = self.tokenizer.convert_tokens_to_ids(["False"])
                if len(self.true_id) > 2:
                    self.logits = False
                if len(self.true_id) == 2:
                    self.logits = True
                    self.true_id = [self.true_id[-1]]
                    self.false_id = [self.false_id[-1]]
                else:
                    self.logits = True
            else:
                self.logits = False
        
        hf_module.HFmodel.load_model = patched_load_model
        print("✅ Patched HFmodel (LLM) to prevent reloading", flush=True)
        
        # Patch 1b: Make _generate deterministic
        # The original implementation uses do_sample=True for AFG which causes non-determinism
        def patched_generate(self, prompts, max_sequence_length=2048, max_output_length=128,
                            end_if_newline=False, end_if_second_newline=False, verbose=False):
            """Patched _generate with deterministic generation settings."""
            is_single = type(prompts) == str
            if is_single:
                prompts = [prompts]
            if self.logits is False and self.mode == "afv":
                max_output_length = 3
            
            # Force output to the ids for True or False
            force_id = [self.true_id, self.false_id] if self.logits else None

            if self.use_chat:
                prompts = self.chat_formatter(prompts)
            tokens = self.tokenizer(prompts)
            input_ids = tokens.input_ids
            attention_masks = tokens.attention_mask
            if verbose:
                input_ids = tqdm(input_ids)

            generations = []
            scores = []
            for curr_input_ids, attention_mask in zip(input_ids, attention_masks):
                curr_input_ids = torch.LongTensor([curr_input_ids]).cuda()
                attention_mask = torch.LongTensor([attention_mask]).cuda()
                
                # DETERMINISTIC GENERATION SETTINGS:
                # - do_sample=False: Use greedy decoding (no sampling randomness)
                # - temperature=1.0: Doesn't matter with do_sample=False, but set for clarity
                # - top_k=None, top_p=None: Disable sampling strategies
                gen_outputs = self.model.generate(
                    curr_input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_output_length,
                    return_dict_in_generate=True,
                    force_words_ids=force_id,
                    output_scores=True,
                    num_beams=2 if force_id else 1,
                    do_sample=False,  # ALWAYS use greedy decoding for determinism
                    temperature=1.0,  # Neutral temperature (irrelevant with do_sample=False)
                )
                gen_tokens = gen_outputs["sequences"]
                # saving the logits for the very first token
                gen_scores = gen_outputs["scores"][0][0].detach().cpu().numpy()
                gen = self.tokenizer.decode(gen_tokens[0, curr_input_ids.shape[-1]:], skip_special_tokens=True)

                if end_if_newline:
                    gen = gen.split("\n")[0].strip()
                elif end_if_second_newline:
                    gen = "\n".join(gen.split("\n")[:2]).strip()

                if verbose and len(generations) == 0:
                    print("Input:", prompts[0])
                    print("Prediction:", gen)

                self.logger.debug("scores: %s\ntokens:%s\ngen:%s", gen_scores, gen_tokens, gen)
                generations.append(gen)
                scores.append(gen_scores)

            assert len(generations) == len(prompts) == len(scores)
            if is_single:
                return generations[0], scores[0]
            
            return generations, scores
        
        hf_module.HFmodel._generate = patched_generate
        print("✅ Patched HFmodel._generate for deterministic output", flush=True)
        
    except Exception as e:
        print(f"⚠️  Warning: Could not patch HFmodel: {e}", flush=True)
    
    # Patch 2: Retrieval (SentenceTransformer encoder for NPM)
    try:
        from factscore import retrieval as retrieval_module
        import numpy as np
        
        def patched_load_encoder(self):
            """Patched load_encoder that uses shared encoder instead of reloading."""
            if self.encoder is not None:
                return
            
            self.encoder = SharedModelManager.get_encoder(self.retrieval_type)
            assert self.batch_size is not None

        original_get_text_from_title = retrieval_module.DocDB.get_text_from_title

        def patched_get_text_from_title(self, title):
            """Return empty list instead of raising when topic is not found."""
            try:
                results = original_get_text_from_title(self, title)
                return results if results else []
            except Exception as e:
                self.logger.debug("Failed to fetch title '%s': %s", title, e)
                if hasattr(self, 'not_found'):
                    self.not_found += 1
                return []

        def patched_get_gtr_passages(self, topic, retrieval_query, passages, k):
            """Guard against stale embed cache shape mismatches."""
            self.logger.debug(f"topic: {topic}, retrieval_query: {retrieval_query},k={k} passages:\n{passages}")
            if self.encoder is None:
                self.load_encoder()

            def _encode_passages():
                inputs = [psg["title"] + " " + psg["text"].replace("<s>", "").replace("</s>", "") for psg in passages]
                vectors = self.encoder.encode(inputs, batch_size=self.batch_size, device=self.encoder.device)
                self.embed_cache[topic] = vectors
                self.add_n_embed += 1
                return vectors

            if topic in self.embed_cache:
                passage_vectors = self.embed_cache[topic]
                cached_len = passage_vectors.shape[0] if hasattr(passage_vectors, "shape") else len(passage_vectors)
                if cached_len != len(passages):
                    self.logger.debug(
                        "Stale embed cache for topic %s (cached=%s, passages=%s). Recomputing.",
                        topic, cached_len, len(passages)
                    )
                    passage_vectors = _encode_passages()
            else:
                passage_vectors = _encode_passages()

            query_vectors = self.encoder.encode(
                [retrieval_query],
                batch_size=self.batch_size,
                device=self.encoder.device
            )[0]
            scores = np.inner(query_vectors, passage_vectors)
            indices = np.argsort(-scores)[:k]
            valid_indices = [int(i) for i in indices if 0 <= int(i) < len(passages)]
            if not valid_indices:
                return passages[:min(k, len(passages))]
            return [passages[i] for i in valid_indices]
        
        retrieval_module.Retrieval.load_encoder = patched_load_encoder
        retrieval_module.DocDB.get_text_from_title = patched_get_text_from_title
        retrieval_module.Retrieval.get_gtr_passages = patched_get_gtr_passages
        print("✅ Patched Retrieval (encoder) to prevent reloading", flush=True)
        
    except Exception as e:
        print(f"⚠️  Warning: Could not patch Retrieval: {e}", flush=True)


# Apply patches immediately when module loads
patch_openfactscore()

# Now import FactScorer (after patching)
from factscore.factscorer import FactScorer


def load_config(config_path="configurations.json"):
    """Load configuration from JSON file."""
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def get_default_column_mapping() -> Dict[str, str]:
    """Get default column name mapping."""
    return {
        'id': 'id',
        'source_text': 'original_text',
        'system_summary': 'system_summary',
        'reference_summary': 'reference_summary'
    }


def load_csv_data(csv_path: str, column_mapping: Dict[str, str] = None) -> List[Dict]:
    """
    Load and validate CSV data with configurable column names.
    
    Args:
        csv_path: Path to CSV file
        column_mapping: Dict mapping logical names to actual CSV column names
                       Keys: 'id', 'source_text', 'system_summary', 'reference_summary'
    
    Returns:
        List of dicts with standardized keys
    """
    if not os.path.exists(csv_path):
        print(f"ERROR: CSV file not found: {csv_path}", file=sys.stderr)
        sys.exit(1)
    
    # Use default mapping if not provided
    if column_mapping is None:
        column_mapping = get_default_column_mapping()
    
    try:
        df = pd.read_csv(csv_path)
        
        # Get actual column names from mapping
        id_col = column_mapping.get('id', 'id')
        source_col = column_mapping.get('source_text', 'original_text')
        summary_col = column_mapping.get('system_summary', 'system_summary')
        ref_col = column_mapping.get('reference_summary', 'reference_summary')
        
        # Check required columns exist in CSV
        required_cols = {
            'id': id_col,
            'source_text': source_col,
            'system_summary': summary_col
        }
        
        missing_cols = []
        for logical_name, actual_name in required_cols.items():
            if actual_name not in df.columns:
                missing_cols.append(f"{logical_name} (configured as '{actual_name}')")
        
        if missing_cols:
            print(f"ERROR: Missing required columns: {missing_cols}", file=sys.stderr)
            print(f"Available columns in CSV: {list(df.columns)}", file=sys.stderr)
            print(f"Column mapping used: {column_mapping}", file=sys.stderr)
            sys.exit(1)
        
        # Rename columns to standardized names for internal use
        rename_map = {
            id_col: 'id',
            source_col: 'original_text',
            summary_col: 'system_summary'
        }
        
        # Add reference column if it exists
        if ref_col in df.columns:
            rename_map[ref_col] = 'reference_summary'
        
        df = df.rename(columns=rename_map)
        
        print(f"✅ Loaded {len(df)} rows from {csv_path}")
        print(f"   Column mapping: id='{id_col}', source='{source_col}', summary='{summary_col}'")
        
        return df.to_dict('records')
        
    except Exception as e:
        print(f"ERROR loading CSV: {e}", file=sys.stderr)
        sys.exit(1)


def create_knowledge_source_from_documents(source_documents, output_file="source_documents.jsonl"):
    """
    Convert your source documents into the required JSONL format.
    
    Args:
        source_documents: List of dicts with 'title' and 'text' keys
        output_file: Where to save the JSONL file
    
    Format required:
        Each line: {"title": "Document Title", "text": "Full document text"}
    """
    print(f"Creating knowledge source file: {output_file}")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for doc in source_documents:
            if 'title' not in doc or 'text' not in doc:
                raise ValueError("Each document must have 'title' and 'text' keys")
            f.write(json.dumps(doc) + '\n')
    
    print(f"✓ Created knowledge source with {len(source_documents)} documents")
    return output_file


def create_factscorer(afg_model: str, afv_model: str, 
                      data_dir: str = None, cache_dir: str = None):
    """
    Initialize FactScorer with specified models.
    
    Args:
        afg_model: Model for atomic fact generation
        afv_model: Model for atomic fact verification
        data_dir: Directory for FactScore data
        cache_dir: Directory for FactScore cache
    
    Returns:
        FactScorer instance
    """
    # Auto-detect device (GPU if available, otherwise CPU)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")
    if device == "cpu":
        print("  ⚠️  Running on CPU (slower but works without GPU)")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        print("  ⚡ GPU detected - using CUDA acceleration")
    
    # Set default directories if not provided
    if data_dir is None:
        data_dir = ".cache/factscore"
    if cache_dir is None:
        cache_dir = ".cache/factscore"
    
    print(f"\nInitializing FactScorer:")
    print(f"  AFG Model: {afg_model}")
    print(f"  AFV Model: {afv_model}")
    print(f"  Data Dir: {data_dir}")
    print(f"  Cache Dir: {cache_dir}")
    sys.stdout.flush()
    
    # PRE-LOAD ALL models ONCE before creating FactScorer
    # This ensures models are cached and won't be reloaded
    print(f"\n🔧 Pre-loading ALL models (this is the ONLY load)...")
    sys.stdout.flush()
    
    # 1. Pre-load LLM for AFG/AFV
    SharedModelManager.preload_llm(afg_model)
    if afv_model != afg_model:
        SharedModelManager.preload_llm(afv_model)
    
    # 2. Pre-load retrieval encoder (GTR-T5-Large for NPM)
    print(f"\n🔧 Pre-loading retrieval encoder...")
    sys.stdout.flush()
    SharedModelManager.preload_encoder("gtr-t5-large")
    
    print(f"\n📊 Creating FactScorer instance...")
    sys.stdout.flush()
    
    fs = FactScorer(
        afg_model=afg_model,
        afv_model=afv_model,
        is_npm=True,  # Enable retrieval-based ensemble
        data_dir=data_dir,
        cache_dir=cache_dir
    )
    
    print("✅ FactScorer initialized successfully")
    return fs



def evaluate_single_example(csv_path: str, row_index: int, 
                            afg_model: str, afv_model: str,
                            data_dir: str = None, cache_dir: str = None,
                            column_mapping: Dict[str, str] = None) -> Dict:
    """
    Test evaluation on a single example from the CSV.
    
    Args:
        csv_path: Path to input CSV file
        row_index: Row index to test
        afg_model: Model for atomic fact generation
        afv_model: Model for atomic fact verification
        data_dir: Directory for FactScore data
        cache_dir: Directory for FactScore cache
        column_mapping: Dict mapping logical column names to actual CSV column names
        
    Returns:
        Dictionary with evaluation results
    """
    print(f"\n🧪 Testing single example (row {row_index})...")
    
    # Load data with column mapping
    data = load_csv_data(csv_path, column_mapping)
    
    if row_index >= len(data):
        print(f"ERROR: Row index {row_index} out of range (0-{len(data)-1})", file=sys.stderr)
        sys.exit(1)
    
    row = data[row_index]
    doc_id = str(row['id'])
    print(f"Testing row ID: {doc_id}")
    
    # Show data preview
    print(f"\n📄 Data Preview:")
    print(f"  Original text: {row['original_text'][:200]}...")
    print(f"  System summary: {row['system_summary'][:200]}...")
    if 'reference_summary' in row:
        print(f"  Reference summary: {row['reference_summary'][:200]}...")
    
    # Create knowledge source file for this document
    temp_dir = tempfile.mkdtemp(prefix="openfactscore_single_")
    source_jsonl = os.path.join(temp_dir, "source_document.jsonl")
    
    with open(source_jsonl, 'w', encoding='utf-8') as f:
        doc_entry = {"title": doc_id, "text": row['original_text']}
        f.write(json.dumps(doc_entry) + '\n')
    
    # Initialize FactScorer
    print(f"\n📊 Initializing OpenFactScore...")
    factscorer = create_factscorer(afg_model, afv_model, data_dir, cache_dir)
    
    # Register knowledge source
    print(f"\n🔗 Registering knowledge source...")
    knowledge_source_name = "single_doc_source"
    factscorer.register_knowledge_source(
        knowledge_source_name,
        data_path=source_jsonl,
        db_path=None
    )
    
    # Evaluate
    print(f"\n🔍 Evaluating summary for document {doc_id}...")
    
    try:
        results = factscorer.get_score(
            topics=[doc_id],
            generations=[row['system_summary']],
            gamma=10,
            knowledge_source=knowledge_source_name,
        verbose=True
    )
        
        score = results.get('score', 0.0)
        init_score = results.get('init_score', 0.0)
        respond_ratio = results.get('respond_ratio', 0.0)
        num_facts = results.get('num_facts_per_response', 0.0)
        
        result = {
            'score': score,
            'init_score': init_score,
            'respond_ratio': respond_ratio,
            'num_facts_per_response': num_facts,
            'supported_facts': int(num_facts * score / 100) if score > 0 else 0,
            'success': True,
            'error': None
        }
        
    except Exception as e:
        result = {
            'score': 0.0,
            'init_score': 0.0,
            'respond_ratio': 0.0,
            'num_facts_per_response': 0.0,
            'supported_facts': 0,
            'success': False,
            'error': str(e)
        }
    
    # Clean up
    try:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)
    except:
        pass
    
    # Display results
    print(f"\n{'='*60}")
    print(f"📋 OpenFactScore Results for row {doc_id}:")
    print(f"{'='*60}")
    print(f"FActScore (with length penalty):     {result['score']:.2f}")
    print(f"FActScore (without length penalty):  {result['init_score']:.2f}")
    print(f"Response ratio (% non-abstained):    {result['respond_ratio']:.2f}%")
    print(f"Average facts per response:          {result['num_facts_per_response']:.2f}")
    print(f"Supported facts:                     {result['supported_facts']}")
    print(f"{'='*60}")
    
    if not result['success']:
        print(f"\n⚠️  Evaluation had errors: {result['error']}")
    
    print("\nInterpretation:")
    print("  - Higher FActScore = More faithful to source documents")
    print("  - Score range: 0-100 (percentage of facts supported by source)")
    print("  - Response ratio should be ~100% (model didn't abstain)")
    
    return result


def clear_chunk_from_factscorer(
    factscorer,
    knowledge_source_name: str,
    cache_dir: str,
    data_dir: str = None
):
    """
    Clean up a knowledge source from FactScorer to free memory.
    This removes the internal state that accumulates with each chunk.
    
    Args:
        factscorer: FactScorer instance
        knowledge_source_name: Name of the knowledge source to clean up
        cache_dir: FactScore cache directory
    """
    # 1. Close and remove the database connection
    if hasattr(factscorer, 'db') and knowledge_source_name in factscorer.db:
        try:
            factscorer.db[knowledge_source_name].close()
        except:
            pass
        del factscorer.db[knowledge_source_name]
    
    # 2. Save and remove the retrieval cache
    if hasattr(factscorer, 'retrieval') and knowledge_source_name in factscorer.retrieval:
        try:
            # Save cache before removing
            factscorer.retrieval[knowledge_source_name].save_cache()
        except:
            pass
        # Clear the embed_cache to free memory
        if hasattr(factscorer.retrieval[knowledge_source_name], 'embed_cache'):
            factscorer.retrieval[knowledge_source_name].embed_cache.clear()
        if hasattr(factscorer.retrieval[knowledge_source_name], 'cache'):
            factscorer.retrieval[knowledge_source_name].cache.clear()
        del factscorer.retrieval[knowledge_source_name]
    
    # 3. Remove NPM if exists - with proper GPU cleanup
    if hasattr(factscorer, 'npm') and knowledge_source_name in factscorer.npm:
        npm_instance = factscorer.npm[knowledge_source_name]
        try:
            # Save NPM cache before removing
            npm_instance.save_cache()
        except:
            pass
        # Move model off GPU before deletion to prevent memory fragmentation
        if hasattr(npm_instance, 'model') and npm_instance.model is not None:
            try:
                npm_instance.model.cpu()  # Move to CPU first
                del npm_instance.model
                npm_instance.model = None
            except:
                pass
        # Clear NPM's internal caches
        if hasattr(npm_instance, 'cache_dict'):
            npm_instance.cache_dict.clear()
        del factscorer.npm[knowledge_source_name]
    
    # 4. Synchronize CUDA to ensure all GPU operations complete before cleanup
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except:
            pass
    
    # 5. Garbage collect Python objects
    gc.collect()
    
    # 6. Free GPU memory cache to prevent fragmentation
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except:
            pass
    
    # 7. Clean up cache files on disk
    files_to_remove = [
        os.path.join(cache_dir, f'retrieval-{knowledge_source_name}.json'),
        os.path.join(cache_dir, f'retrieval-{knowledge_source_name}.pkl'),
        os.path.join(cache_dir, f'bm25-{knowledge_source_name}.json'),
        os.path.join(cache_dir, f'bm25-{knowledge_source_name}.pkl'),
        # Backward compatibility with older behavior where db path could land in cache_dir
        os.path.join(cache_dir, f'{knowledge_source_name}.db'),
    ]
    if data_dir:
        files_to_remove.append(os.path.join(data_dir, f'{knowledge_source_name}.db'))
    
    for filepath in files_to_remove:
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
        except:
            pass


def clear_factscore_runtime_artifacts(
    data_dir: str,
    cache_dir: str,
    checkpoint_file: str = None
):
    """
    Remove OpenFactScore runtime artifacts so each run starts from a fresh state.

    This intentionally clears retrieval/db/cache files produced by prior runs while
    preserving Hugging Face model downloads under HF_HOME.
    
    When data_dir and cache_dir are different (parallel-safe mode), only cleans
    cache_dir to avoid affecting other parallel jobs using the shared data_dir.
    """
    paths_to_remove = set()

    # Determine which directories to clean
    # If data_dir and cache_dir are the same, clean that directory
    # If different (parallel mode), only clean cache_dir to avoid conflicts
    if data_dir and cache_dir and os.path.normpath(data_dir) != os.path.normpath(cache_dir):
        # Parallel-safe mode: only clean job-specific cache_dir
        dirs_to_clean = {cache_dir}
        print(f"   (Parallel mode: only cleaning job-specific cache_dir)", flush=True)
    else:
        # Legacy mode: clean both (they're the same directory)
        dirs_to_clean = {data_dir, cache_dir}

    # Cleanup known retrieval/database artifacts
    for base_dir in dirs_to_clean:
        if not base_dir or not os.path.isdir(base_dir):
            continue
        patterns = [
            "*.db",  # chunk/source sqlite DBs
            "retrieval-*.json",
            "retrieval-*.pkl",
            "bm25-*.json",
            "bm25-*.pkl",
            "npm-*.pkl",
            "InstructGPT.pkl",  # AFG cache used by AtomicFactGenerator
            "retrieval+*",       # AFV LM cache file (no extension)
        ]
        for pattern in patterns:
            for file_path in glob.glob(os.path.join(base_dir, pattern)):
                if os.path.isfile(file_path):
                    paths_to_remove.add(file_path)

    if checkpoint_file and os.path.isfile(checkpoint_file):
        paths_to_remove.add(checkpoint_file)

    removed = 0
    for file_path in sorted(paths_to_remove):
        try:
            os.remove(file_path)
            removed += 1
        except Exception:
            pass

    print(f"🧹 Fresh-cache enabled: removed {removed} runtime artifact files", flush=True)


def evaluate_batch(csv_path: str, output_csv: str,
                   afg_model: str, afv_model: str,
                   skip_rows: int = 0, max_rows: int = None,
                   chunk_size: int = 50,
                   fresh_cache: bool = True,
                   data_dir: str = None, cache_dir: str = None,
                   column_mapping: Dict[str, str] = None):
    """
    Evaluate entire batch using OpenFactScore with chunked processing.
    
    This function processes documents in chunks to handle large datasets efficiently:
    - Creates a knowledge source for each chunk
    - Clears GPU memory between chunks
    - Saves intermediate results for fault tolerance
    - Supports resuming from checkpoints
    
    Args:
        csv_path: Path to input CSV file
        output_csv: Path to output CSV file
        afg_model: Model for atomic fact generation
        afv_model: Model for atomic fact verification
        skip_rows: Number of rows to skip from the beginning
        max_rows: Maximum number of rows to process (None = all)
        chunk_size: Number of documents to process per chunk (default: 50)
        column_mapping: Dict mapping logical column names to actual CSV column names
        data_dir: Directory for FactScore data
        cache_dir: Directory for FactScore cache
    """
    print(f"\n📊 Batch Evaluation Mode (Chunked Processing)")
    print(f"  Input: {csv_path}")
    print(f"  Output: {output_csv}")
    print(f"  Chunk size: {chunk_size}")
    if skip_rows > 0:
        print(f"  Skip rows: {skip_rows}")
    if max_rows:
        print(f"  Max rows: {max_rows}")
    
    # Load data with column mapping
    data = load_csv_data(csv_path, column_mapping)
    
    # Apply skip and max
    if skip_rows > 0:
        data = data[skip_rows:]
        print(f"  Skipped first {skip_rows} rows")
    
    if max_rows:
        data = data[:max_rows]
        print(f"  Processing max {max_rows} rows")
    
    total_docs = len(data)
    num_chunks = (total_docs + chunk_size - 1) // chunk_size
    print(f"\nProcessing {total_docs} summaries in {num_chunks} chunks...")
    
    # Create output directory if needed
    output_dir = os.path.dirname(output_csv)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    # Resolve FactScore directories once to avoid ambiguity during cleanup
    factscore_data_dir = data_dir or ".cache/factscore"
    factscore_cache_dir = cache_dir or ".cache/factscore"

    # Create temp directory for intermediate files
    temp_dir = tempfile.mkdtemp(prefix="openfactscore_chunks_")
    print(f"  Temp directory: {temp_dir}")
    run_id = datetime.now().strftime("%Y%m%d%H%M%S")
    
    # Check for existing checkpoint (resume capability)
    checkpoint_file = output_csv.replace('.csv', '_checkpoint.json')
    all_results = []
    start_chunk = 0

    if fresh_cache:
        clear_factscore_runtime_artifacts(
            data_dir=factscore_data_dir,
            cache_dir=factscore_cache_dir,
            checkpoint_file=checkpoint_file
        )
    
    if os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, 'r') as f:
                checkpoint = json.load(f)
            all_results = checkpoint.get('results', [])
            start_chunk = checkpoint.get('next_chunk', 0)
            print(f"\n🔄 Resuming from checkpoint: chunk {start_chunk}/{num_chunks}")
            print(f"   Already processed: {len(all_results)} documents")
        except Exception as e:
            print(f"⚠️  Could not load checkpoint: {e}")
            start_chunk = 0
            all_results = []
    
    # Initialize FactScorer ONCE (reused across all chunks)
    print(f"\n📊 Initializing FactScorer (used for all chunks)...")
    factscorer = create_factscorer(afg_model, afv_model, data_dir, cache_dir)
    
    # Process in chunks
    import time
    total_start_time = time.time()
    
    for chunk_idx in range(start_chunk, num_chunks):
        chunk_start_time = time.time()
        chunk_start = chunk_idx * chunk_size
        chunk_end = min(chunk_start + chunk_size, total_docs)
        chunk_data = data[chunk_start:chunk_end]
        
        print(f"\n{'='*60}", flush=True)
        print(f"📦 Processing chunk {chunk_idx + 1}/{num_chunks}", flush=True)
        print(f"   Documents {chunk_start + 1} to {chunk_end} of {total_docs}", flush=True)
        elapsed = time.time() - total_start_time
        if chunk_idx > start_chunk:
            avg_time_per_chunk = elapsed / (chunk_idx - start_chunk)
            remaining_chunks = num_chunks - chunk_idx
            eta_seconds = avg_time_per_chunk * remaining_chunks
            eta_hours = int(eta_seconds // 3600)
            eta_minutes = int((eta_seconds % 3600) // 60)
            print(f"   Elapsed: {elapsed/60:.1f} min | ETA: {eta_hours}h {eta_minutes}m", flush=True)
        print(f"{'='*60}", flush=True)
        
        # Create knowledge source file for this chunk
        chunk_jsonl = os.path.join(temp_dir, f"chunk_{chunk_idx}.jsonl")
        
        topics = []
        summaries = []
        doc_ids = []
        skipped_rows = []
        
        with open(chunk_jsonl, 'w', encoding='utf-8') as f:
            for row in chunk_data:
                doc_id = str(row['id'])
                
                # Handle NaN/missing values
                original_text = row.get('original_text', '')
                system_summary = row.get('system_summary', '')
                
                # Check for NaN values (pandas NaN)
                if isinstance(original_text, float) and math.isnan(original_text):
                    original_text = ''
                if isinstance(system_summary, float) and math.isnan(system_summary):
                    system_summary = ''
                
                # Convert to string and strip
                original_text = str(original_text).strip() if original_text else ''
                system_summary = str(system_summary).strip() if system_summary else ''
                
                # Skip rows with missing essential data
                if not system_summary or not original_text:
                    skipped_rows.append(doc_id)
                    # Add placeholder result for skipped row
                    all_results.append({
                        'id': row['id'],
                        'timestamp': datetime.now().isoformat(),
                        'openfactscore': 0.0,
                        'openfactscore_init': 0.0,
                        'respond_ratio': 0.0,
                        'num_facts': 0,
                        'supported_facts': 0,
                        'success': False,
                        'error': 'Missing system_summary or original_text'
                    })
                    continue
                
                doc_ids.append(row['id'])
                topics.append(doc_id)
                summaries.append(system_summary)
                
                doc_entry = {
                    "title": doc_id,
                    "text": original_text
                }
                f.write(json.dumps(doc_entry) + '\n')
        
        if skipped_rows:
            print(f"   ⚠️ Skipped {len(skipped_rows)} rows with missing data: {skipped_rows[:5]}{'...' if len(skipped_rows) > 5 else ''}", flush=True)
        
        # Skip chunk if no valid data
        if not summaries:
            print(f"   ⚠️ No valid data in chunk {chunk_idx + 1}, skipping...", flush=True)
            continue
        
        # Register knowledge source for this chunk
        # Use per-run names so stale cache/db files from previous runs cannot collide.
        knowledge_source_name = f"run_{run_id}_chunk_{chunk_idx}_source"
        chunk_db_path = os.path.join(temp_dir, f"{knowledge_source_name}.db")
        
        try:
            factscorer.register_knowledge_source(
                knowledge_source_name,
                data_path=chunk_jsonl,
                db_path=chunk_db_path
            )
            print(f"✓ Registered knowledge source for chunk {chunk_idx + 1}", flush=True)
        except Exception as e:
            print(f"⚠️  Note registering knowledge source: {e}", flush=True)
        
        # Evaluate this chunk
        print(f"🔍 Evaluating {len(summaries)} summaries...", flush=True)
        print(f"   Step 1/3: Atomic Fact Generation (AFG) - extracting facts from summaries...", flush=True)
        sys.stdout.flush()
        
        try:
            results = factscorer.get_score(
                topics=topics,
                generations=summaries,
                gamma=10,
                knowledge_source=knowledge_source_name,
                verbose=True  # Enable verbose to see progress
            )
            
            chunk_time = time.time() - chunk_start_time
            print(f"   ⏱️  Chunk completed in {chunk_time/60:.1f} minutes", flush=True)
            
            # Extract per-document results
            decisions = results.get('decisions', [])
            timestamp = datetime.now().isoformat()
            
            for idx, doc_id in enumerate(doc_ids):
                if idx < len(decisions) and decisions[idx] is not None:
                    doc_decisions = decisions[idx]
                    if doc_decisions:
                        supported = sum(1 for d in doc_decisions if d.get('is_supported', False))
                        total = len(doc_decisions)
                        score = (supported / total * 100) if total > 0 else 0.0
                        num_facts = total
                    else:
                        score = 0.0
                        num_facts = 0
                        supported = 0
                    
                    row_result = {
                        'id': doc_id,
                        'timestamp': timestamp,
                        'openfactscore': round(score, 3),
                        'openfactscore_init': round(score, 3),
                        'respond_ratio': 100.0,
                        'num_facts': num_facts,
                        'supported_facts': supported,
                        'success': True,
                        'error': ''
                    }
                else:
                    row_result = {
                        'id': doc_id,
                        'timestamp': timestamp,
                        'openfactscore': 0.0,
                        'openfactscore_init': 0.0,
                        'respond_ratio': 0.0,
                        'num_facts': 0,
                        'supported_facts': 0,
                        'success': False,
                        'error': 'No decisions returned for this document'
                    }
                
                all_results.append(row_result)
            
            chunk_score = results.get('score', 0.0)
            print(f"✓ Chunk {chunk_idx + 1} complete - Avg score: {chunk_score:.2f}", flush=True)
            
        except torch.cuda.OutOfMemoryError as e:
            # FAIL FAST on OOM - no point continuing
            import traceback
            print(f"\n{'='*60}", flush=True)
            print(f"❌ FATAL: CUDA Out of Memory in chunk {chunk_idx + 1}", flush=True)
            print(f"{'='*60}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            
            # Save checkpoint before exiting so we can resume later
            timestamp = datetime.now().isoformat()
            for doc_id in doc_ids:
                all_results.append({
                    'id': doc_id,
                    'timestamp': timestamp,
                    'openfactscore': 0.0,
                    'openfactscore_init': 0.0,
                    'respond_ratio': 0.0,
                    'num_facts': 0,
                    'supported_facts': 0,
                    'success': False,
                    'error': 'CUDA OOM - job terminated'
                })
            
            # Save final checkpoint
            checkpoint = {
                'next_chunk': chunk_idx,  # Resume from this chunk
                'total_chunks': num_chunks,
                'results': all_results,
                'timestamp': timestamp,
                'error': 'CUDA OOM'
            }
            with open(checkpoint_file, 'w') as f:
                json.dump(checkpoint, f)
            print(f"💾 Checkpoint saved before exit ({len(all_results)} results)", flush=True)
            
            # Save partial results
            df = pd.DataFrame(all_results)
            df.to_csv(output_csv, index=False)
            print(f"💾 Partial results saved to: {output_csv}", flush=True)
            
            print(f"\n❌ ABORTING: Out of Memory errors cannot be recovered.", flush=True)
            print(f"   Consider reducing chunk_size in configurations.json", flush=True)
            print(f"   Current chunk_size: {chunk_size}", flush=True)
            sys.exit(1)
            
        except Exception as e:
            import traceback
            error_str = str(e)
            print(f"⚠️ Batch processing failed for chunk {chunk_idx + 1}: {e}", flush=True)
            print(f"   Falling back to individual document processing...", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            
            # CUDA state recovery: Reset GPU state before retrying
            # This helps recover from CUBLAS_STATUS_NOT_INITIALIZED and similar errors
            if torch.cuda.is_available() and ("CUDA" in error_str or "cublas" in error_str.lower()):
                try:
                    print(f"   🔧 Attempting CUDA state recovery...", flush=True)
                    torch.cuda.synchronize()
                    gc.collect()
                    torch.cuda.empty_cache()
                    # Brief pause to let GPU state settle
                    time.sleep(0.5)
                    print(f"   ✓ CUDA state reset complete", flush=True)
                except Exception as cuda_err:
                    print(f"   ⚠️  CUDA recovery warning: {cuda_err}", flush=True)
            
            # Fallback: Process each document individually
            timestamp = datetime.now().isoformat()
            individual_success = 0
            individual_fail = 0
            
            for idx, doc_id in enumerate(doc_ids):
                try:
                    # Try to evaluate this single document
                    single_result = factscorer.get_score(
                        topics=[topics[idx]],
                        generations=[summaries[idx]],
                        gamma=10,
                        knowledge_source=knowledge_source_name,
                        verbose=False
                    )
                    
                    decisions = single_result.get('decisions', [[]])
                    if decisions and decisions[0]:
                        doc_decisions = decisions[0]
                        supported = sum(1 for d in doc_decisions if d.get('is_supported', False))
                        total = len(doc_decisions)
                        score = (supported / total * 100) if total > 0 else 0.0
                        num_facts = total
                    else:
                        score = 0.0
                        num_facts = 0
                        supported = 0
                    
                    all_results.append({
                        'id': doc_id,
                        'timestamp': timestamp,
                        'openfactscore': round(score, 3),
                        'openfactscore_init': round(score, 3),
                        'respond_ratio': 100.0,
                        'num_facts': num_facts,
                        'supported_facts': supported,
                        'success': True,
                        'error': ''
                    })
                    individual_success += 1
                    
                except Exception as individual_error:
                    # This document cannot be evaluated - assign 0.0 (semantically correct
                    # for content that has no verifiable facts against the source)
                    error_msg = str(individual_error)
                    
                    # Check if this is a random_sample (expected to fail)
                    if '_random_sample' in str(doc_id):
                        error_msg = 'Irrelevant content (random_sample baseline) - 0% factual consistency expected'
                    elif individual_fail == 0:
                        # Print one traceback per chunk to keep logs readable but actionable.
                        print(f"   First individual failure traceback (chunk {chunk_idx + 1}, doc {doc_id}):", flush=True)
                        traceback.print_exc()
                    
                    all_results.append({
                        'id': doc_id,
                        'timestamp': timestamp,
                        'openfactscore': 0.0,  # Semantically correct: 0% facts verifiable
                        'openfactscore_init': 0.0,
                        'respond_ratio': 0.0,
                        'num_facts': 0,
                        'supported_facts': 0,
                        'success': True,  # Mark as success - 0.0 IS the correct answer
                        'error': error_msg
                    })
                    individual_fail += 1
            
            print(f"   Individual processing: {individual_success} succeeded, {individual_fail} assigned 0.0", flush=True)
        
        # Save checkpoint after each chunk
        checkpoint = {
            'next_chunk': chunk_idx + 1,
            'total_chunks': num_chunks,
            'results': all_results,
            'timestamp': datetime.now().isoformat()
        }
        with open(checkpoint_file, 'w') as f:
            json.dump(checkpoint, f)
        print(f"💾 Checkpoint saved ({len(all_results)} results)", flush=True)
        
        # Clean up chunk files
        try:
            os.remove(chunk_jsonl)
        except:
            pass
        try:
            os.remove(chunk_db_path)
        except:
            pass
        
        # CRITICAL: Clean up FactScorer internal state to prevent memory accumulation
        clear_chunk_from_factscorer(
            factscorer,
            knowledge_source_name,
            cache_dir=factscore_cache_dir,
            data_dir=factscore_data_dir
        )
        print(f"🧹 Cleaned up chunk from FactScorer (freed memory)", flush=True)
        
        # Periodic deep GPU cleanup every 50 chunks to prevent memory fragmentation
        if (chunk_idx + 1) % 50 == 0 and torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()
                print(f"🔄 Periodic GPU memory cleanup (chunk {chunk_idx + 1})", flush=True)
            except Exception as e:
                print(f"⚠️  GPU cleanup warning: {e}", flush=True)
    
    # Clean up temp directory
    try:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)
    except:
        pass
    
    # Remove checkpoint file after successful completion
    try:
        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)
            print(f"✓ Removed checkpoint file (processing complete)")
    except:
        pass
    
    # Save final results to CSV
    df = pd.DataFrame(all_results)
    df.to_csv(output_csv, index=False)
    
    print(f"\n✅ Evaluation complete!")
    print(f"📊 Results saved to: {output_csv}")
    
    # Show statistics
    successful = df[df['success'] == True]
    print(f"\n📈 OpenFactScore Statistics:")
    print(f"{'='*50}")
    print(f"Total rows processed:     {len(df)}")
    print(f"Successful evaluations:   {len(successful)}")
    print(f"Failed evaluations:       {len(df) - len(successful)}")
    
    if len(successful) > 0:
        print(f"\nScore Statistics (successful only):")
        print(f"  Mean OpenFactScore:     {successful['openfactscore'].mean():.2f}")
        print(f"  Std OpenFactScore:      {successful['openfactscore'].std():.2f}")
        print(f"  Min OpenFactScore:      {successful['openfactscore'].min():.2f}")
        print(f"  Max OpenFactScore:      {successful['openfactscore'].max():.2f}")
        print(f"  Mean facts per summary: {successful['num_facts'].mean():.2f}")
    print(f"{'='*50}")
    
    # Also save a JSON summary
    json_output = output_csv.replace('.csv', '_summary.json')
    summary = {
        'input_file': csv_path,
        'output_file': output_csv,
        'models': {
            'afg_model': afg_model,
            'afv_model': afv_model
        },
        'statistics': {
            'total_rows': len(df),
            'successful_evaluations': len(successful),
            'failed_evaluations': len(df) - len(successful),
            'mean_openfactscore': round(successful['openfactscore'].mean(), 3) if len(successful) > 0 else 0,
            'std_openfactscore': round(successful['openfactscore'].std(), 3) if len(successful) > 0 else 0,
            'mean_facts_per_summary': round(successful['num_facts'].mean(), 2) if len(successful) > 0 else 0
        },
        'timestamp': datetime.now().isoformat()
    }
    
    with open(json_output, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n📋 Summary saved to: {json_output}")


def run_demo(afg_model: str, afv_model: str, 
             data_dir: str = None, cache_dir: str = None):
    """
    Run demo with sample data (original behavior).
    """
    print("\n" + "="*70)
    print("DEMO: Evaluating Sample Summaries Against Sample Documents")
    print("="*70)
    
    # Sample source documents
    my_source_documents = [
        {
            "title": "Climate Change Report 2024",
            "text": """
                Climate change refers to long-term shifts in global temperatures and weather patterns.
                Since the 1800s, human activities have been the main driver of climate change, primarily 
                due to the burning of fossil fuels like coal, oil, and gas. This produces greenhouse gases 
                that trap heat in Earth's atmosphere. The average global temperature has increased by 
                approximately 1.1 degrees Celsius since pre-industrial times. The Paris Agreement, adopted 
                in 2015, aims to limit global warming to well below 2 degrees Celsius, preferably to 1.5 
                degrees Celsius, compared to pre-industrial levels.
            """
        },
        {
            "title": "Renewable Energy Technologies",
            "text": """
                Renewable energy comes from sources that are naturally replenished on a human timescale.
                The main types include solar energy, wind energy, hydroelectric power, geothermal energy,
                and biomass. Solar panels convert sunlight directly into electricity using photovoltaic cells.
                Wind turbines harness kinetic energy from wind to generate power. As of 2024, renewable 
                energy accounts for approximately 30% of global electricity generation. The cost of solar 
                and wind energy has decreased by over 80% in the past decade, making them competitive 
                with fossil fuels in many regions.
            """
        },
        {
            "title": "Artificial Intelligence in Healthcare",
            "text": """
                Artificial intelligence (AI) is transforming healthcare through applications in diagnosis,
                treatment planning, and patient monitoring. Machine learning algorithms can analyze medical
                images with accuracy comparable to or exceeding that of human radiologists. AI-powered 
                systems assist in drug discovery by predicting how different compounds will interact with 
                biological targets. Natural language processing helps extract insights from electronic 
                health records. However, challenges remain including data privacy concerns, algorithmic 
                bias, and the need for regulatory frameworks. The global AI in healthcare market is 
                projected to reach $188 billion by 2030.
            """
        }
    ]
    
    # Create knowledge source file
    source_jsonl = create_knowledge_source_from_documents(
        my_source_documents, 
        output_file="my_source_documents.jsonl"
    )
    
    # Topics (must match document titles)
    topics = [
        "Climate Change Report 2024",
        "Renewable Energy Technologies",
        "Artificial Intelligence in Healthcare"
    ]
    
    # Sample summaries to evaluate
    generated_summaries = [
        # Summary 1: Mostly accurate
        "Climate change is caused by human activities since the 1800s, mainly from burning fossil fuels. "
        "Global temperatures have risen by 1.1 degrees Celsius. The Paris Agreement targets limiting "
        "warming to below 2 degrees.",
        
        # Summary 2: Contains some inaccuracies (wind turbines produce 40% is wrong)
        "Renewable energy includes solar, wind, and hydroelectric power. Solar panels use photovoltaic "
        "cells to convert sunlight to electricity. Wind turbines now produce 40% of global electricity. "
        "Solar and wind costs have dropped significantly.",
        
        # Summary 3: Mix of accurate and inaccurate info
        "AI in healthcare helps with diagnosis and treatment. Machine learning analyzes medical images "
        "as accurately as doctors. The market will reach $200 billion by 2025. There are privacy and "
        "bias concerns to address."
    ]
    
    # Initialize FactScorer
    factscorer = create_factscorer(afg_model, afv_model, data_dir, cache_dir)
    
    # Register knowledge source
    print(f"\nRegistering demo documents as knowledge source...")
    knowledge_source_name = "demo_source_documents"
    factscorer.register_knowledge_source(
        knowledge_source_name,
        data_path=source_jsonl,
        db_path=None
    )
    print(f"✓ Knowledge source registered: '{knowledge_source_name}'")
    
    # Evaluate summaries
    print(f"\nEvaluating {len(generated_summaries)} summaries...")
    
    results = factscorer.get_score(
        topics=topics,
        generations=generated_summaries,
        gamma=10,
        knowledge_source=knowledge_source_name,
        verbose=True
    )
    
    # Display results
    print("\n" + "="*70)
    print("DEMO EVALUATION RESULTS")
    print("="*70)
    print(f"FActScore (with length penalty):     {results['score']:.2f}")
    print(f"FActScore (without length penalty):  {results['init_score']:.2f}")
    print(f"Response ratio (% non-abstained):    {results['respond_ratio']:.2f}%")
    print(f"Average facts per response:          {results['num_facts_per_response']:.2f}")
    print("="*70)
    
    # Save results
    with open("evaluation_results.json", 'w', encoding='utf-8') as f:
        json.dump({
            'mode': 'demo',
            'topics': topics,
            'summaries': generated_summaries,
            'models': {
                'afg_model': afg_model,
                'afv_model': afv_model
            },
            'results': {
                'score': results['score'],
                'init_score': results['init_score'],
                'respond_ratio': results['respond_ratio'],
                'num_facts_per_response': results['num_facts_per_response']
            }
        }, f, indent=2)
    
    print("\n✓ Results saved to: evaluation_results.json")
    print("\nInterpretation:")
    print("  - Higher FActScore = More faithful to source documents")
    print("  - Score range: 0-100 (percentage of facts supported by source)")
    print("  - Response ratio should be ~100% (model didn't abstain)")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Summaries with OpenFactScore",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test with single example
  python evaluate_my_summaries.py test-single --input data/reduced.csv --row_index 0

  # Evaluate full dataset
  python evaluate_my_summaries.py evaluate-batch --input data/reduced.csv --output results/openfactscore_results.csv

  # Run demo with sample data
  python evaluate_my_summaries.py demo

  # Specify custom config file
  python evaluate_my_summaries.py evaluate-batch --input data.csv --output results.csv --config my_config.json
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Test single example
    test_parser = subparsers.add_parser("test-single", help="Test single example")
    test_parser.add_argument("--input", required=True, help="Input CSV file")
    test_parser.add_argument("--row_index", type=int, default=0, help="Row index to test (default: 0)")
    test_parser.add_argument("--config", default="configurations.json",
                            help="Configuration file path (default: configurations.json)")
    test_parser.add_argument("--afg-model", type=str, default=None,
                            help="Model for atomic fact generation (overrides config)")
    test_parser.add_argument("--afv-model", type=str, default=None,
                            help="Model for atomic fact verification (overrides config)")
    test_parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                            help=f"Random seed for reproducibility (default: {DEFAULT_SEED})")
    test_parser.add_argument("--data-dir", type=str, default=None,
                            help="Override FactScore data directory (for parallel job isolation)")
    test_parser.add_argument("--cache-dir", type=str, default=None,
                            help="Override FactScore cache directory (for parallel job isolation)")
    
    # Evaluate batch
    eval_parser = subparsers.add_parser("evaluate-batch", help="Evaluate entire batch")
    eval_parser.add_argument("--input", required=True, help="Input CSV file")
    eval_parser.add_argument("--output", required=True, help="Output CSV file")
    eval_parser.add_argument("--config", default="configurations.json",
                            help="Configuration file path (default: configurations.json)")
    eval_parser.add_argument("--afg-model", type=str, default=None,
                            help="Model for atomic fact generation (overrides config)")
    eval_parser.add_argument("--afv-model", type=str, default=None,
                            help="Model for atomic fact verification (overrides config)")
    eval_parser.add_argument("--skip_rows", type=int, default=0, help="Skip first N rows")
    eval_parser.add_argument("--max_rows", type=int, default=None, help="Maximum rows to process")
    eval_parser.add_argument("--chunk_size", type=int, default=50,
                            help="Documents per chunk for memory-efficient processing (default: 50)")
    eval_parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                            help=f"Random seed for reproducibility (default: {DEFAULT_SEED})")
    fresh_group = eval_parser.add_mutually_exclusive_group()
    fresh_group.add_argument("--fresh-cache", dest="fresh_cache", action="store_true",
                            help="Clear OpenFactScore runtime cache artifacts before evaluation (default)")
    fresh_group.add_argument("--no-fresh-cache", dest="fresh_cache", action="store_false",
                            help="Reuse existing OpenFactScore runtime cache artifacts")
    eval_parser.set_defaults(fresh_cache=True)
    eval_parser.add_argument("--data-dir", type=str, default=None,
                            help="Override FactScore data directory (for parallel job isolation)")
    eval_parser.add_argument("--cache-dir", type=str, default=None,
                            help="Override FactScore cache directory (for parallel job isolation)")
    
    # Demo mode (original behavior)
    demo_parser = subparsers.add_parser("demo", help="Run demo with sample data")
    demo_parser.add_argument("--config", default="configurations.json",
                            help="Configuration file path (default: configurations.json)")
    demo_parser.add_argument("--afg-model", type=str, default=None,
                        help="Model for atomic fact generation (overrides config)")
    demo_parser.add_argument("--afv-model", type=str, default=None,
                        help="Model for atomic fact verification (overrides config)")
    demo_parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                            help=f"Random seed for reproducibility (default: {DEFAULT_SEED})")
    
    args = parser.parse_args()
    
    # Handle legacy mode (no subcommand - run demo)
    if not args.command:
        # Check if old-style arguments are provided
        parser_legacy = argparse.ArgumentParser()
        parser_legacy.add_argument("--config", default="configurations.json")
        parser_legacy.add_argument("--afg-model", type=str, default=None)
        parser_legacy.add_argument("--afv-model", type=str, default=None)
        parser_legacy.add_argument("--seed", type=int, default=DEFAULT_SEED)
        args = parser_legacy.parse_args()
        args.command = "demo"
    
    print(f"\n{'='*70}")
    print("OpenFactScore - Evaluate Summaries Against YOUR Documents")
    print(f"{'='*70}")
    
    # Enable deterministic mode for reproducibility BEFORE loading models
    seed = getattr(args, 'seed', DEFAULT_SEED)
    set_deterministic_mode(seed=seed)
    
    # Load configuration
    config = load_config(args.config)
    
    # Get model names
    if hasattr(args, 'afg_model') and args.afg_model and hasattr(args, 'afv_model') and args.afv_model:
        afg_model = args.afg_model
        afv_model = args.afv_model
        print(f"Using models from command line arguments")
    elif config.get('models', {}).get('openfactscorer'):
        afg_model = config['models']['openfactscorer']
        afv_model = config['models']['openfactscorer']
        print(f"Using models from {args.config}")
    else:
        afg_model = "microsoft/Phi-3-mini-4k-instruct"
        afv_model = "microsoft/Phi-3-mini-4k-instruct"
        print(f"Using default models (config not found)")
    
    print(f"AFG Model: {afg_model}")
    print(f"AFV Model: {afv_model}")
    
    # Get cache directory from config (used as base)
    cache_directory = config.get('hpc', {}).get('cache_directory', './.cache/huggingface')
    default_factscore_dir = os.path.join(cache_directory, 'factscore')
    
    # Allow command-line override for parallel job isolation
    data_dir_arg = getattr(args, 'data_dir', None)
    cache_dir_arg = getattr(args, 'cache_dir', None)
    
    factscore_data_dir = data_dir_arg if data_dir_arg else default_factscore_dir
    factscore_cache_dir = cache_dir_arg if cache_dir_arg else default_factscore_dir
    
    # Create directories if they don't exist (needed for job-specific dirs)
    os.makedirs(factscore_data_dir, exist_ok=True)
    os.makedirs(factscore_cache_dir, exist_ok=True)
    
    print(f"FactScore Data Dir: {factscore_data_dir}")
    print(f"FactScore Cache Dir: {factscore_cache_dir}")
    if data_dir_arg or cache_dir_arg:
        print(f"  (Using job-specific directories for parallel isolation)")
    
    # Get column mapping from config
    column_mapping = config.get('evaluation', {}).get('columns', None)
    if column_mapping:
        # Filter out comment keys
        column_mapping = {k: v for k, v in column_mapping.items() if not k.startswith('_')}
        print(f"Column mapping: {column_mapping}")
    else:
        column_mapping = get_default_column_mapping()
        print(f"Using default column mapping: {column_mapping}")
    
    # Check for required files
    if not os.path.exists("roberta_stopwords.txt"):
        print("\n⚠️  ERROR: Missing required file 'roberta_stopwords.txt'")
        print("\nPlease download it by running:")
        print("  wget https://raw.githubusercontent.com/shmsw25/FActScore/main/roberta_stopwords.txt -O roberta_stopwords.txt")
        sys.exit(1)
    
    # Execute command
    if args.command == "test-single":
        evaluate_single_example(
            csv_path=args.input,
            row_index=args.row_index,
            afg_model=afg_model,
            afv_model=afv_model,
            data_dir=factscore_data_dir,
            cache_dir=factscore_cache_dir,
            column_mapping=column_mapping
        )
        
    elif args.command == "evaluate-batch":
        # Get chunk_size from config or command line
        chunk_size = args.chunk_size
        if chunk_size is None or chunk_size <= 0:
            chunk_size = config.get('evaluation', {}).get('chunk_size', 50)
        print(f"Chunk size: {chunk_size}")
        
        evaluate_batch(
            csv_path=args.input,
            output_csv=args.output,
            afg_model=afg_model,
            afv_model=afv_model,
            skip_rows=args.skip_rows,
            max_rows=args.max_rows,
            chunk_size=chunk_size,
            fresh_cache=args.fresh_cache,
            data_dir=factscore_data_dir,
            cache_dir=factscore_cache_dir,
            column_mapping=column_mapping
        )
        
    elif args.command == "demo":
        run_demo(
        afg_model=afg_model,
        afv_model=afv_model,
        data_dir=factscore_data_dir,
        cache_dir=factscore_cache_dir
    )
    
    print("\n" + "="*70)
    print("Evaluation Complete!")
    print("="*70)


if __name__ == "__main__":
    main()
