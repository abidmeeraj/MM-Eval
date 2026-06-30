#!/usr/bin/env python3
"""
Image Diversity Evaluation using Truncated CLIP Entropy (TCE).

This script evaluates the visual diversity of selected image sets using the
image-diversity library's TCE (Truncated CLIP Entropy) metric.

Component 3 of MM-Eval: Measuring Visual Diversity in Selected Image Set

Usage:
    # Test single example:
    python evaluate_diversity.py test-single --input data/summary_images.csv --row_index 0
    
    # Batch evaluation:
    python evaluate_diversity.py evaluate-batch --input data/summary_images.csv --output results/diversity_results.csv
    
    # Via pipeline runner:
    bash scripts/run_local.sh --component diversity
"""

import os
import sys
import json
import argparse
import tempfile
import shutil
import subprocess
import re
import pandas as pd
import numpy as np
from typing import List, Optional, Tuple
import ast
import io
import lmdb
from PIL import Image
from tqdm import tqdm

# Check if image_diversity is installed (we use it via subprocess CLI)
def check_image_diversity_installed():
    """Check if image-diversity package is installed."""
    import shutil
    
    # Print debug info about Python executable
    print(f"  sys.executable: {sys.executable}")
    
    # Method 1: Check if package is installed via importlib (fast, no model loading)
    try:
        import importlib.util
        spec = importlib.util.find_spec("image_diversity")
        if spec is not None:
            print(f"  ✅ image-diversity package found (via importlib)")
            global WORKING_PYTHON_EXE
            WORKING_PYTHON_EXE = sys.executable
            return True
    except Exception as e:
        print(f"  ⚠️ importlib check failed: {e}")
    
    # Method 2: Fallback - check via pip list (doesn't load the module)
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "show", "image-diversity"],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0 and "Name: image-diversity" in result.stdout:
            print(f"  ✅ image-diversity package found (via pip)")
            WORKING_PYTHON_EXE = sys.executable
            return True
    except Exception as e:
        print(f"  ⚠️ pip check failed: {e}")
    
    return False

WORKING_PYTHON_EXE = sys.executable  # Default, will be updated by check

IMAGE_DIVERSITY_AVAILABLE = None  # Will be checked on first use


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


def compute_diversity_score(
    image_paths: List[str],
    lmdb_env,
    div_type: str = "TCE",
    max_n_eigs: int = 20
) -> Tuple[float, int]:
    """
    Compute diversity score for a set of images using subprocess.
    
    Uses the image-diversity command-line interface to allow dynamic n_eigs
    based on the number of images. This is necessary because n_eigs must be
    less than the number of samples (images).
    
    Args:
        image_paths: List of image paths in LMDB
        lmdb_env: LMDB environment for loading images
        div_type: Type of diversity metric ("TCE" or "TIE")
        max_n_eigs: Maximum number of eigenvalues (default: 20)
    
    Returns:
        Tuple of (diversity_score, num_images)
    """
    num_images = len(image_paths)
    
    # Handle edge cases: 0 or 1 images
    if num_images < 2:
        return 0.0, num_images
    
    # Create temporary directory for images
    temp_dir = tempfile.mkdtemp(prefix="diversity_eval_")
    
    try:
        # Extract images from LMDB to temp directory
        valid_images = 0
        for i, img_path in enumerate(image_paths):
            try:
                image = get_image_from_lmdb(lmdb_env, img_path)
                # Save to temp directory with simple numeric names
                output_path = os.path.join(temp_dir, f"img_{i:04d}.jpg")
                image.save(output_path, "JPEG", quality=95)
                valid_images += 1
            except Exception as e:
                print(f"  ⚠️ Failed to load image {img_path}: {e}")
                continue
        
        # Check if we still have enough images after loading
        if valid_images < 2:
            return 0.0, valid_images
        
        # Calculate appropriate n_eigs: must be < number of images
        # n_eigs represents the number of principal components to use
        n_eigs = min(valid_images - 1, max_n_eigs)
        
        # Use subprocess to call image-diversity CLI with dynamic n_eigs
        # This is necessary because the Python API doesn't accept n_eigs parameter
        # Use the working Python executable found during initialization
        cmd = [
            WORKING_PYTHON_EXE, "-m", "image_diversity",
            temp_dir,
            "--div_type", div_type.upper(),
            "--n_eigs", str(n_eigs)
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout per image set
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"image_diversity failed: {result.stderr}")
        
        # Parse the output to extract the score
        # The CLI outputs something like: "TCE: 0.123456" or just a number
        output = result.stdout.strip()
        
        # Try to extract the numeric score from the output
        score = parse_diversity_output(output, div_type)
        
        return float(score), valid_images
        
    finally:
        # Clean up temporary directory
        shutil.rmtree(temp_dir, ignore_errors=True)


def parse_diversity_output(output: str, div_type: str) -> float:
    """
    Parse the output from image-diversity CLI to extract the score.
    
    Args:
        output: Raw output from the CLI
        div_type: Type of diversity metric ("TCE" or "TIE")
    
    Returns:
        The diversity score as a float
    """
    # Try to find a pattern like "TCE: 0.123" or "TIE: 0.123"
    pattern = rf'{div_type.upper()}\s*[:=]?\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)'
    match = re.search(pattern, output, re.IGNORECASE)
    if match:
        return float(match.group(1))
    
    # Try to find just a number (if the output is just the score)
    lines = output.strip().split('\n')
    for line in reversed(lines):  # Check from the end
        line = line.strip()
        try:
            return float(line)
        except ValueError:
            # Try to extract any floating point number from the line
            numbers = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', line)
            if numbers:
                return float(numbers[-1])  # Take the last number
    
    raise ValueError(f"Could not parse diversity score from output: {output}")


def test_single(args):
    """Test diversity evaluation on a single example."""
    print("\n" + "=" * 60)
    print("  Testing Single Example - Image Diversity (TCE)")
    print("=" * 60)
    
    # Check if image-diversity is installed
    if not check_image_diversity_installed():
        print("❌ image-diversity library not available")
        print("   Install with: pip install image-diversity")
        sys.exit(1)
    
    # Load configuration
    config = load_config(args.config)
    diversity_config = config.get('diversity', {})
    columns_config = config.get('evaluation', {}).get('columns', {})
    
    # Get column names
    id_col = columns_config.get('id', 'Article_ID')
    selected_images_col = columns_config.get('selected_images', 'selected_images')
    
    # Load data
    print(f"\n📂 Loading data from: {args.input}")
    df = pd.read_csv(args.input)
    print(f"   Total rows: {len(df)}")
    
    # Validate required columns exist
    if selected_images_col not in df.columns:
        print(f"\n❌ ERROR: Required column '{selected_images_col}' not found in CSV!")
        print(f"   Available columns: {list(df.columns)}")
        print(f"\n   Please either:")
        print(f"   1. Use a CSV that contains the '{selected_images_col}' column")
        print(f"   2. Update 'evaluation.columns.selected_images' in configurations.json")
        sys.exit(1)
    
    if args.row_index >= len(df):
        print(f"❌ Row index {args.row_index} out of range (max: {len(df) - 1})")
        sys.exit(1)
    
    row = df.iloc[args.row_index]
    
    # Parse image paths
    image_paths_str = row.get(selected_images_col, "")
    image_paths = parse_image_paths(image_paths_str)
    
    print(f"\n📋 Sample Details:")
    print(f"   Row index: {args.row_index}")
    print(f"   ID: {row.get(id_col, 'N/A')}")
    print(f"   Number of images: {len(image_paths)}")
    
    if image_paths:
        print(f"   Image paths:")
        for i, p in enumerate(image_paths[:5]):  # Show first 5
            print(f"      {i+1}. {p}")
        if len(image_paths) > 5:
            print(f"      ... and {len(image_paths) - 5} more")
    
    # Open LMDB
    lmdb_path = diversity_config.get('images_lmdb_path', 'data/Images_LMDBs/test_images.lmdb')
    print(f"\n📁 Opening LMDB: {lmdb_path}")
    
    if not os.path.exists(lmdb_path):
        print(f"❌ LMDB path not found: {lmdb_path}")
        sys.exit(1)
    
    lmdb_env = lmdb.open(lmdb_path, readonly=True, lock=False)
    
    # Compute diversity using subprocess (calls image-diversity CLI)
    print(f"\n🧮 Computing diversity score...")
    div_type = diversity_config.get('div_type', 'TCE')
    max_n_eigs = diversity_config.get('n_eigs', 20)
    
    score, num_valid = compute_diversity_score(
        image_paths=image_paths,
        lmdb_env=lmdb_env,
        div_type=div_type,
        max_n_eigs=max_n_eigs
    )
    
    # Close LMDB
    lmdb_env.close()
    
    # Display results
    print(f"\n" + "=" * 60)
    print(f"  Results")
    print("=" * 60)
    print(f"   Diversity Type: {div_type}")
    print(f"   Number of Images: {len(image_paths)}")
    print(f"   Valid Images Loaded: {num_valid}")
    print(f"   n_eigs used: {min(num_valid - 1, max_n_eigs) if num_valid >= 2 else 'N/A'}")
    print(f"   Diversity Score: {score:.6f}")
    
    if len(image_paths) < 2:
        print(f"\n   ⚠️ Note: Diversity score is 0 because less than 2 images")
    
    print("\n✅ Test completed successfully!")


def evaluate_batch(args):
    """Run batch diversity evaluation."""
    print("\n" + "=" * 60)
    print("  Batch Evaluation - Image Diversity (TCE)")
    print("=" * 60)
    
    # Check if image-diversity is installed
    if not check_image_diversity_installed():
        print("❌ image-diversity library not available")
        print("   Install with: pip install image-diversity")
        sys.exit(1)
    
    # Load configuration
    config = load_config(args.config)
    diversity_config = config.get('diversity', {})
    eval_config = config.get('evaluation', {})
    columns_config = eval_config.get('columns', {})
    
    # Get column names
    id_col = columns_config.get('id', 'Article_ID')
    selected_images_col = columns_config.get('selected_images', 'selected_images')
    
    # Get evaluation parameters
    max_rows = args.max_rows if args.max_rows else eval_config.get('max_instances')
    skip_rows = args.skip_rows if args.skip_rows else eval_config.get('skip_instances', 0)
    
    # Load data
    print(f"\n📂 Loading data from: {args.input}")
    df = pd.read_csv(args.input)
    total_rows = len(df)
    print(f"   Total rows in file: {total_rows}")
    
    # Validate required columns exist
    missing_cols = []
    if selected_images_col not in df.columns:
        missing_cols.append(f"'{selected_images_col}' (for image paths)")
    if id_col not in df.columns:
        print(f"   ⚠️ Warning: ID column '{id_col}' not found, will use row index instead")
    
    if missing_cols:
        print(f"\n❌ ERROR: Required column(s) not found in CSV!")
        for col in missing_cols:
            print(f"   - {col}")
        print(f"\n   Available columns: {list(df.columns)}")
        print(f"\n   Please either:")
        print(f"   1. Use a CSV that contains the required columns")
        print(f"   2. Update column mappings in 'evaluation.columns' in configurations.json")
        sys.exit(1)
    
    print(f"   Using column '{selected_images_col}' for image paths")
    
    # Check for empty image paths (potential data issue warning)
    empty_count = df[selected_images_col].isna().sum() + (df[selected_images_col] == '').sum()
    if empty_count > 0:
        print(f"   ⚠️ Warning: {empty_count} rows have empty/null image paths")
    
    # Apply skip and max
    if skip_rows > 0:
        df = df.iloc[skip_rows:]
        print(f"   Skipping first {skip_rows} rows")
    
    if max_rows and max_rows < len(df):
        df = df.iloc[:max_rows]
        print(f"   Limiting to {max_rows} rows")
    
    print(f"   Rows to process: {len(df)}")
    
    # Open LMDB
    lmdb_path = diversity_config.get('images_lmdb_path', 'data/Images_LMDBs/test_images.lmdb')
    print(f"\n📁 Opening LMDB: {lmdb_path}")
    
    if not os.path.exists(lmdb_path):
        print(f"❌ LMDB path not found: {lmdb_path}")
        sys.exit(1)
    
    lmdb_env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False)
    
    # Get diversity parameters
    div_type = diversity_config.get('div_type', 'TCE')
    max_n_eigs = diversity_config.get('n_eigs', 20)
    
    print(f"\n🧮 Computing diversity scores (using subprocess)...")
    print(f"   Diversity Type: {div_type}")
    print(f"   Max n_eigs: {max_n_eigs} (will be reduced if fewer images)")
    
    # Process each row
    results = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        row_id = row.get(id_col, idx)
        
        # Parse image paths
        image_paths_str = row.get(selected_images_col, "")
        image_paths = parse_image_paths(image_paths_str)
        
        # Compute diversity score using subprocess
        try:
            score, num_valid = compute_diversity_score(
                image_paths=image_paths,
                lmdb_env=lmdb_env,
                div_type=div_type,
                max_n_eigs=max_n_eigs
            )
        except Exception as e:
            print(f"\n  ⚠️ Error processing row {idx} (ID: {row_id}): {e}")
            score = 0.0
            num_valid = 0
        
        # Calculate actual n_eigs used
        actual_n_eigs = min(num_valid - 1, max_n_eigs) if num_valid >= 2 else 0
        
        results.append({
            id_col: row_id,
            'num_images': len(image_paths),
            'num_valid_images': num_valid,
            'n_eigs_used': actual_n_eigs,
            'diversity_score': score,
            'diversity_type': div_type
        })
    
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
    print(f"   Rows with 0-1 images (score=0): {len(results_df[results_df['num_images'] < 2])}")
    print(f"   Rows with 2+ images: {len(results_df[results_df['num_images'] >= 2])}")
    
    # Statistics for rows with 2+ images
    valid_scores = results_df[results_df['num_images'] >= 2]['diversity_score']
    if len(valid_scores) > 0:
        print(f"\n   Statistics (for rows with 2+ images):")
        print(f"      Mean score: {valid_scores.mean():.6f}")
        print(f"      Std dev: {valid_scores.std():.6f}")
        print(f"      Min: {valid_scores.min():.6f}")
        print(f"      Max: {valid_scores.max():.6f}")
    
    print(f"\n   Results saved to: {output_path}")
    print("\n✅ Batch evaluation completed successfully!")


def main():
    parser = argparse.ArgumentParser(
        description="Image Diversity Evaluation using TCE (Truncated CLIP Entropy)",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Test single command
    test_parser = subparsers.add_parser('test-single', help='Test on a single example')
    test_parser.add_argument('--input', required=True, help='Path to input CSV file')
    test_parser.add_argument('--row_index', type=int, default=0, help='Row index to test')
    test_parser.add_argument('--config', default='configurations.json', help='Configuration file')
    test_parser.add_argument('--device', default='auto', help='Device: auto, cuda, or cpu')
    
    # Batch evaluation command
    batch_parser = subparsers.add_parser('evaluate-batch', help='Run batch evaluation')
    batch_parser.add_argument('--input', required=True, help='Path to input CSV file')
    batch_parser.add_argument('--output', required=True, help='Path to output CSV file')
    batch_parser.add_argument('--config', default='configurations.json', help='Configuration file')
    batch_parser.add_argument('--max_rows', type=int, help='Maximum rows to process')
    batch_parser.add_argument('--skip_rows', type=int, default=0, help='Rows to skip')
    batch_parser.add_argument('--device', default='auto', help='Device: auto, cuda, or cpu')
    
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

