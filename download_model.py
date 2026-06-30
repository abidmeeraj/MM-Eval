#!/usr/bin/env python3
"""
Model downloader for offline use.

This script downloads Hugging Face models to cache for offline use in training and inference.
Models are read from configurations.json by default, or can be specified via command line.

Supported models:
    - LLaVA models (e.g., llava-hf/llava-1.5-7b-hf for relevance, llava-hf/llava-onevision-qwen2-7b-ov-hf)
    - LLaMA models (e.g., meta-llama/Llama-2-7b-chat-hf)
    - Mistral models (e.g., mistralai/Mistral-7B-Instruct-v0.3)
    - Vision models (e.g., google/siglip-so400m-patch14-384)
    - DeBERTa models (e.g., microsoft/deberta-v3-base)
    - OpenAI CLIP models (e.g., ViT-B/32, ViT-L/14 for image diversity)
    - Any other Hugging Face model

Usage: 
    # Download models from configurations.json:
    python download_model.py
    
    # Download specific model by name:
    python download_model.py mistralai/Mistral-7B-Instruct-v0.3
    
    # Download specific model type from config:
    python download_model.py --config-key g_eval
    
    # Download CLIP model for diversity:
    python download_model.py --config-key clip_diversity
    
    # Download LLaVA model for relevance evaluation:
    python download_model.py --config-key relevance_model
    
    # Or via shell script:
    bash scripts/download_model.sh

For offline evaluation after download:
    export TRANSFORMERS_OFFLINE=1
    export HF_HUB_OFFLINE=1
"""

import os
import sys
import json
import shutil
import argparse
import torch
from transformers import (
    AutoProcessor, 
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    LlavaForConditionalGeneration,
    LlavaOnevisionForConditionalGeneration
)

# Try to import sentence_transformers for OpenFactScore retrieval models
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("⚠️  sentence-transformers not installed. Install with: pip install sentence-transformers")

# Try to import CLIP for image diversity models
try:
    import clip
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False
    print("⚠️  CLIP not installed. Install with: pip install git+https://github.com/openai/CLIP.git")

# Valid CLIP model names
CLIP_MODELS = ["RN50", "RN101", "RN50x4", "RN50x16", "RN50x64", 
               "ViT-B/32", "ViT-B/16", "ViT-L/14", "ViT-L/14@336px"]

def load_config(config_path="configurations.json"):
    """Load configuration from JSON file."""
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        return config
    except FileNotFoundError:
        print(f"❌ Config file not found: {config_path}")
        return None
    except json.JSONDecodeError as e:
        print(f"❌ Error parsing config file: {e}")
        return None

def get_model_info(model_name):
    """Determine model type and download parameters based on model name."""
    model_lower = model_name.lower()
    
    # OpenAI CLIP models (for image diversity)
    if model_name in CLIP_MODELS:
        return {
            "type": "openai-clip",
            "model_class": None,  # Uses clip.load()
            "tokenizer_class": None,  # Included in CLIP
            "description": f"OpenAI CLIP model for image diversity ({model_name})",
            "size_gb": 1.7 if "ViT-L" in model_name else 0.6,
            "dtype": None,  # Handled by CLIP
            "use_attn_implementation": False,
            "needs_processor": False,
            "is_sentence_transformer": False,
            "is_openai_clip": True
        }
    
    # Sentence-transformers models (for OpenFactScore retrieval)
    elif model_name.startswith("sentence-transformers/") or "gtr" in model_lower or model_name in ["sentence-transformers/gtr-t5-large"]:
        return {
            "type": "sentence-transformer",
            "model_class": None,  # Uses SentenceTransformer class
            "tokenizer_class": None,  # Included in SentenceTransformer
            "description": "Sentence Transformer model (embedding/retrieval)",
            "size_gb": 1.3 if "t5-large" in model_lower else 0.5,
            "dtype": None,  # Handled by SentenceTransformer
            "use_attn_implementation": False,
            "needs_processor": False,
            "is_sentence_transformer": True
        }
    
    # Vision models (Hugging Face CLIP/SigLIP)
    elif "siglip" in model_lower or ("clip" in model_lower and "/" in model_name):
        return {
            "type": "vision",
            "model_class": AutoModel,
            "tokenizer_class": AutoProcessor,
            "description": "Vision-language model (SigLIP/CLIP)",
            "size_gb": 1.5,
            "dtype": torch.bfloat16,
            "use_attn_implementation": True,
            "needs_processor": True,
            "is_sentence_transformer": False
        }
    
    # LLaVA multimodal models
    elif "llava" in model_lower:
        # Distinguish between LLaVA 1.5 and LLaVA OneVision
        if "onevision" in model_lower:
            return {
                "type": "llava-onevision",
                "model_class": LlavaOnevisionForConditionalGeneration,
                "tokenizer_class": AutoProcessor,
                "description": "LLaVA OneVision multimodal model",
                "size_gb": 15,
                "dtype": torch.float16,
                "use_attn_implementation": False,
                "needs_processor": True,
                "is_sentence_transformer": False
            }
        else:
            # LLaVA 1.5 and other LLaVA variants
            return {
                "type": "llava",
                "model_class": LlavaForConditionalGeneration,
                "tokenizer_class": AutoProcessor,
                "description": "LLaVA multimodal model (1.5/1.6)",
                "size_gb": 14,
                "dtype": torch.float16,
                "use_attn_implementation": False,
                "needs_processor": True,
                "is_sentence_transformer": False
            }
    
    # LLaMA models
    elif "llama" in model_lower:
        return {
            "type": "llama",
            "model_class": AutoModelForCausalLM,
            "tokenizer_class": AutoTokenizer,
            "description": "LLaMA language model",
            "size_gb": 13 if "13b" in model_lower else 7,
            "dtype": torch.float16,
            "use_attn_implementation": False,
            "needs_processor": False,
            "is_sentence_transformer": False
        }
    
    # Mistral models
    elif "mistral" in model_lower or "mixtral" in model_lower:
        return {
            "type": "mistral",
            "model_class": AutoModelForCausalLM,
            "tokenizer_class": AutoTokenizer,
            "description": "Mistral/Mixtral language model",
            "size_gb": 14 if "7b" in model_lower else 30,
            "dtype": torch.float16,
            "use_attn_implementation": False,
            "needs_processor": False,
            "is_sentence_transformer": False
        }
    
    # Phi models
    elif "phi" in model_lower:
        return {
            "type": "phi",
            "model_class": AutoModelForCausalLM,
            "tokenizer_class": AutoTokenizer,
            "description": "Microsoft Phi model",
            "size_gb": 4,
            "dtype": torch.float16,
            "use_attn_implementation": False,
            "needs_processor": False,
            "is_sentence_transformer": False
        }
    
    # RoBERTa models (for NLI/FactScore)
    elif "roberta" in model_lower:
        return {
            "type": "roberta",
            "model_class": AutoModel,
            "tokenizer_class": AutoTokenizer,
            "description": "RoBERTa model (NLI/fact verification)",
            "size_gb": 1.4 if "large" in model_lower else 0.5,
            "dtype": torch.float32,
            "use_attn_implementation": False,
            "needs_processor": False,
            "is_sentence_transformer": False
        }
    
    # DeBERTa models (for OpenFactScorer)
    elif "deberta" in model_lower:
        return {
            "type": "deberta",
            "model_class": AutoModel,
            "tokenizer_class": AutoTokenizer,
            "description": "DeBERTa model (NLI/factuality checking)",
            "size_gb": 1 if "base" in model_lower else 2.5,
            "dtype": torch.float32,  # DeBERTa typically uses float32
            "use_attn_implementation": False,
            "needs_processor": False,
            "is_sentence_transformer": False
        }
    
    # Generic fallback for other models
    else:
        return {
            "type": "generic",
            "model_class": AutoModel,
            "tokenizer_class": AutoTokenizer,
            "description": "Generic Hugging Face model",
            "size_gb": 5,
            "dtype": torch.float16,
            "use_attn_implementation": False,
            "needs_processor": False,
            "is_sentence_transformer": False
        }

def get_models_from_config(config_path="configurations.json", config_key=None):
    """
    Get model names from configuration file.
    
    Args:
        config_path: Path to configuration file
        config_key: Specific key to get (e.g., 'g_eval', 'openfactscorer'), or None for all
        
    Returns:
        List of model names to download
    """
    config = load_config(config_path)
    if not config:
        return []
    
    models_config = config.get('models', {})
    if not models_config:
        print("⚠️  No 'models' section found in config")
        return []
    
    # If specific key requested, return only that model
    if config_key:
        if config_key in models_config and not config_key.startswith('_'):
            return [models_config[config_key]]
        else:
            print(f"⚠️  Model key '{config_key}' not found in config")
            return []
    
    # Otherwise, return all non-comment models
    models = []
    for key, value in models_config.items():
        if not key.startswith('_') and isinstance(value, str):
            models.append(value)
    
    return models


def download_model(model_name, cache_home):
    """Download a single model and its tokenizer/processor."""
    # Get model information
    model_info = get_model_info(model_name)
    
    print(f"\n{'='*60}")
    print(f"🎯 Model: {model_name}")
    print(f"📝 Type: {model_info['type']}")
    print(f"ℹ️  Description: {model_info['description']}")
    print(f"📦 Estimated size: ~{model_info['size_gb']:.1f} GB")
    print(f"{'='*60}")
    
    # Check available disk space
    free_space = shutil.disk_usage(cache_home).free
    free_gb = free_space / (1024**3)
    print(f"💿 Available space in cache directory: {free_gb:.1f} GB")
    
    required_space = model_info['size_gb']
    if free_gb < required_space:
        print(f"⚠️  Warning: Low disk space (needs ~{required_space}GB, have {free_gb:.1f}GB)")
        response = input("Continue anyway? (y/N): ").strip().lower()
        if response != 'y':
            print("❌ Download cancelled by user.")
            return False
    
    try:
        print(f"\n📥 Downloading {model_name}...")
        estimated_time = int(model_info['size_gb'] * 2)  # ~2 min per GB
        print(f"⏳ Estimated time: ~{estimated_time} minutes...")
        
        # Handle OpenAI CLIP models separately
        if model_info.get('is_openai_clip', False):
            if not CLIP_AVAILABLE:
                print("❌ CLIP library not available")
                print("💡 Install with: pip install git+https://github.com/openai/CLIP.git")
                return False
            
            # Download CLIP to ~/.cache/clip (the default location where image-diversity looks)
            # This ensures the model is found without needing symlinks
            clip_cache_dir = os.path.expanduser("~/.cache/clip")
            os.makedirs(clip_cache_dir, exist_ok=True)
            
            print(f"🖼️  Downloading OpenAI CLIP model to: {clip_cache_dir}")
            device = "cpu"  # Download to CPU
            model, preprocess = clip.load(model_name, device=device, download_root=clip_cache_dir)
            print(f"✅ CLIP model downloaded to cache")
            
            # Test the model
            print("🧪 Testing model...")
            import torch
            from PIL import Image
            # Create a dummy image for testing
            dummy_image = Image.new("RGB", (224, 224), color=(128, 128, 128))
            image_input = preprocess(dummy_image).unsqueeze(0).to(device)
            with torch.no_grad():
                image_features = model.encode_image(image_input)
            print(f"✅ Model test successful (embedding dimension: {image_features.shape[-1]})")
            
            del model, preprocess
            print(f"\n🎉 {model_name} download complete!")
            print(f"📁 CLIP cache location: {clip_cache_dir}")
            return True
        
        # Handle sentence-transformers models separately
        if model_info.get('is_sentence_transformer', False):
            if not SENTENCE_TRANSFORMERS_AVAILABLE:
                print("❌ sentence-transformers library not available")
                print("💡 Install with: pip install sentence-transformers")
                return False
            
            print(f"🔤 Downloading sentence-transformer model...")
            model = SentenceTransformer(model_name)
            print(f"✅ Sentence-transformer model downloaded to cache")
            
            # Test the model
            print("🧪 Testing model...")
            test_embedding = model.encode("Test sentence")
            print(f"✅ Model test successful (embedding dimension: {len(test_embedding)})")
            
            del model
            print(f"\n🎉 {model_name} download complete!")
            return True
        
        # Handle regular transformers models
        # Prepare model loading arguments
        model_kwargs = {
            "dtype": model_info['dtype'],
            "low_cpu_mem_usage": True,
            "device_map": "cpu",  # Don't load to GPU during download
            "trust_remote_code": True
        }
        
        # Add attention implementation if needed
        if model_info['use_attn_implementation']:
            model_kwargs["attn_implementation"] = "sdpa"
        
        # Download model
        print(f"🤖 Downloading {model_info['type']} model...")
        model_class = model_info['model_class']
        try:
            model = model_class.from_pretrained(model_name, **model_kwargs)
        except TypeError as e:
            # Some model classes don't support trust_remote_code parameter
            if "trust_remote_code" in str(e):
                print("  ℹ️  Retrying without trust_remote_code parameter...")
                model_kwargs_no_trust = {k: v for k, v in model_kwargs.items() if k != "trust_remote_code"}
                model = model_class.from_pretrained(model_name, **model_kwargs_no_trust)
            else:
                raise
        print(f"✅ Model downloaded to cache")
        
        # Download tokenizer/processor
        tokenizer_class = model_info['tokenizer_class']
        try:
            if model_info['needs_processor']:
                print("🔤 Downloading processor...")
                tokenizer = tokenizer_class.from_pretrained(model_name, trust_remote_code=True)
                print("✅ Processor downloaded to cache")
            else:
                print("🔤 Downloading tokenizer...")
                tokenizer = tokenizer_class.from_pretrained(model_name, trust_remote_code=True)
                print("✅ Tokenizer downloaded to cache")
        except TypeError as e:
            # Some tokenizer classes don't support trust_remote_code parameter
            if "trust_remote_code" in str(e):
                print("  ℹ️  Retrying without trust_remote_code parameter...")
                if model_info['needs_processor']:
                    print("🔤 Downloading processor...")
                    tokenizer = tokenizer_class.from_pretrained(model_name)
                    print("✅ Processor downloaded to cache")
                else:
                    print("🔤 Downloading tokenizer...")
                    tokenizer = tokenizer_class.from_pretrained(model_name)
                    print("✅ Tokenizer downloaded to cache")
            else:
                raise
        
        # Free memory
        del model, tokenizer
        
        print(f"\n🎉 {model_name} download complete!")
        return True
        
    except Exception as e:
        print(f"❌ Download failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Download Hugging Face models to cache for offline use",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download all models from configurations.json:
  python download_model.py

  # Download specific model by name:
  python download_model.py mistralai/Mistral-7B-Instruct-v0.3

  # Download specific model from config by key:
  python download_model.py --config-key g_eval

  # Use custom config file:
  python download_model.py --config my_config.json
        """
    )
    
    parser.add_argument(
        'model',
        nargs='?',
        help='Model name to download (e.g., mistralai/Mistral-7B-Instruct-v0.3)'
    )
    parser.add_argument(
        '--config',
        default='configurations.json',
        help='Configuration file path (default: configurations.json)'
    )
    parser.add_argument(
        '--config-key',
        help='Download specific model from config by key (e.g., g_eval, openfactscorer)'
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='Download all models listed in configuration file'
    )
    
    args = parser.parse_args()
    
    print("🤗 Hugging Face Model Downloader")
    print("=" * 60)
    
    # Check that cache directory is set (should be done by shell script)
    cache_home = os.environ.get('XDG_CACHE_HOME')
    if not cache_home:
        print("❌ XDG_CACHE_HOME not set!")
        print("💡 Please set: export XDG_CACHE_HOME=\"/path/to/cache\"")
        print("💡 Or run via: bash scripts/download_model.sh")
        return 1
        
    print(f"📁 Using cache directory: {cache_home}")
    
    # Verify transformers is using our cache
    from transformers import utils
    print(f"🔧 Transformers cache dir: {utils.TRANSFORMERS_CACHE}")
    
    # Check internet connection
    print("\n🌐 Checking internet connectivity...")
    try:
        import urllib.request
        urllib.request.urlopen('https://huggingface.co', timeout=10)
        print("✅ Internet connection available")
    except Exception as e:
        print(f"❌ No internet connection: {e}")
        return 1
    
    # Determine which models to download
    models_to_download = []
    
    if args.model:
        # Specific model provided via command line
        models_to_download = [args.model]
        print(f"\n📋 Downloading model from command line: {args.model}")
        
    elif args.config_key:
        # Specific model from config by key
        models_to_download = get_models_from_config(args.config, args.config_key)
        if models_to_download:
            print(f"\n📋 Downloading model for key '{args.config_key}': {models_to_download[0]}")
        else:
            print(f"❌ No model found for key '{args.config_key}'")
            return 1
            
    elif args.all:
        # All models from config
        models_to_download = get_models_from_config(args.config)
        if models_to_download:
            print(f"\n📋 Downloading {len(models_to_download)} models from {args.config}:")
            for model in models_to_download:
                print(f"   - {model}")
        else:
            print(f"❌ No models found in {args.config}")
            return 1
    else:
        # Default: download all models from config
        models_to_download = get_models_from_config(args.config)
        if models_to_download:
            print(f"\n📋 Downloading {len(models_to_download)} models from {args.config}:")
            for model in models_to_download:
                print(f"   - {model}")
        else:
            print("❌ No models specified and none found in config")
            print(f"💡 Usage: python {sys.argv[0]} <model-name>")
            print(f"💡 Example: python {sys.argv[0]} mistralai/Mistral-7B-Instruct-v0.3")
            return 1
    
    # Download each model
    success_count = 0
    failed_models = []
    
    for i, model_name in enumerate(models_to_download, 1):
        if len(models_to_download) > 1:
            print(f"\n{'#'*60}")
            print(f"# Downloading model {i}/{len(models_to_download)}")
            print(f"{'#'*60}")
        
        if download_model(model_name, cache_home):
            success_count += 1
        else:
            failed_models.append(model_name)
    
    # Summary
    print(f"\n{'='*60}")
    print(f"📊 Download Summary")
    print(f"{'='*60}")
    print(f"✅ Successful: {success_count}/{len(models_to_download)}")
    if failed_models:
        print(f"❌ Failed: {len(failed_models)}")
        for model in failed_models:
            print(f"   - {model}")
    
    print(f"\nFor offline evaluation:")
    print(f'   export XDG_CACHE_HOME="{cache_home}"')
    print('   export TRANSFORMERS_OFFLINE=1')
    print('   export HF_HUB_OFFLINE=1')
    print(f"\n📊 Cache locations:")
    print(f"   Hugging Face models: {cache_home}/huggingface/")
    print(f"   CLIP models: ~/.cache/clip/")
    
    return 0 if success_count == len(models_to_download) else 1

if __name__ == "__main__":
    exit(main())
