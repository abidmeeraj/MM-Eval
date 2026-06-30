#!/usr/bin/env python3
"""
Create LMDB Database for MM-Eval Images

This script extracts all images from the MM-Eval dataset folders and stores
them in an LMDB database for efficient access by the evaluation scripts
(evaluate_relevance.py and evaluate_diversity.py).

The LMDB keys will be the full paths to the original images, matching the
paths stored in the unified CSV.

Usage:
    python src/create_mm_eval_lmdb.py --output data/mm_eval_images.lmdb
    python src/create_mm_eval_lmdb.py --output data/mm_eval_images.lmdb --limit 100
"""

import os
import sys
import argparse
import lmdb
from pathlib import Path
from PIL import Image
import io
from tqdm import tqdm
from typing import Optional, List, Set


# Default paths
DEFAULT_META_EVAL_PATH = "data/meta_eval_data"
DEFAULT_OUTPUT_PATH = "data/mm_eval_images.lmdb"


def get_all_image_paths(meta_eval_path: str, limit: Optional[int] = None) -> List[str]:
    """
    Collect all image paths from the MM-Eval dataset.
    
    Args:
        meta_eval_path: Path to meta_eval_data folder
        limit: Optional limit on number of folders to process
        
    Returns:
        List of all image file paths
    """
    print(f"Scanning for images in: {meta_eval_path}")
    
    all_folders = [f for f in os.listdir(meta_eval_path) 
                   if os.path.isdir(os.path.join(meta_eval_path, f))]
    
    if limit:
        all_folders = all_folders[:limit]
    
    print(f"Processing {len(all_folders)} folders")
    
    image_paths = []
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}
    
    for folder_name in tqdm(all_folders, desc="Scanning folders"):
        folder_path = os.path.join(meta_eval_path, folder_name)
        
        # Check both source_img and summary_img folders
        for img_subfolder in ['source_img', 'summary_img']:
            img_folder = os.path.join(folder_path, img_subfolder)
            
            if os.path.exists(img_folder):
                for img_file in os.listdir(img_folder):
                    if any(img_file.lower().endswith(ext) for ext in image_extensions):
                        full_path = os.path.join(img_folder, img_file)
                        image_paths.append(full_path)
    
    print(f"Found {len(image_paths)} images")
    return image_paths


def image_to_bytes(image_path: str, max_size: int = 1024) -> bytes:
    """
    Load image and convert to JPEG bytes.
    
    Args:
        image_path: Path to image file
        max_size: Maximum dimension (width or height) to resize to
        
    Returns:
        Image as JPEG bytes
    """
    try:
        with Image.open(image_path) as img:
            # Convert to RGB if necessary (handles RGBA, grayscale, etc.)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize if too large (to save space in LMDB)
            if max(img.size) > max_size:
                ratio = max_size / max(img.size)
                new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
            
            # Convert to bytes
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=95)
            return buffer.getvalue()
            
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None


def create_lmdb(
    meta_eval_path: str,
    output_path: str,
    limit: Optional[int] = None,
    map_size_gb: int = 50
):
    """
    Create LMDB database from MM-Eval images.
    
    Args:
        meta_eval_path: Path to meta_eval_data folder
        output_path: Path for output LMDB
        limit: Optional limit on number of folders
        map_size_gb: LMDB map size in GB
    """
    print(f"\n{'='*60}")
    print("  Creating MM-Eval Images LMDB")
    print(f"{'='*60}")
    print(f"Meta-eval path: {meta_eval_path}")
    print(f"Output LMDB: {output_path}")
    
    # Get all image paths
    image_paths = get_all_image_paths(meta_eval_path, limit)
    
    if not image_paths:
        print("No images found!")
        return
    
    # Create output directory
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    # Remove existing LMDB if present
    if os.path.exists(output_path):
        import shutil
        print(f"Removing existing LMDB: {output_path}")
        shutil.rmtree(output_path)
    
    # Create LMDB
    map_size = map_size_gb * (1024 ** 3)  # GB to bytes
    env = lmdb.open(output_path, map_size=map_size)
    
    success_count = 0
    error_count = 0
    
    with env.begin(write=True) as txn:
        for image_path in tqdm(image_paths, desc="Writing to LMDB"):
            # Normalize path for key (consistent forward slashes)
            key = image_path.replace('\\', '/')
            
            # Convert image to bytes
            img_bytes = image_to_bytes(image_path)
            
            if img_bytes is not None:
                txn.put(key.encode('utf-8'), img_bytes)
                success_count += 1
            else:
                error_count += 1
    
    env.close()
    
    # Print summary
    print(f"\n{'='*60}")
    print("  LMDB Creation Complete")
    print(f"{'='*60}")
    print(f"Successfully stored: {success_count} images")
    print(f"Errors: {error_count}")
    print(f"Output: {output_path}")
    
    # Get LMDB size
    lmdb_size = sum(
        os.path.getsize(os.path.join(output_path, f))
        for f in os.listdir(output_path)
    )
    print(f"LMDB size: {lmdb_size / (1024**3):.2f} GB")


def verify_lmdb(lmdb_path: str, sample_keys: List[str] = None):
    """
    Verify LMDB by reading some sample images.
    
    Args:
        lmdb_path: Path to LMDB
        sample_keys: Optional list of keys to verify
    """
    print(f"\n{'='*60}")
    print("  Verifying LMDB")
    print(f"{'='*60}")
    
    env = lmdb.open(lmdb_path, readonly=True, lock=False)
    
    with env.begin() as txn:
        # Get total count
        cursor = txn.cursor()
        count = sum(1 for _ in cursor)
        print(f"Total entries: {count}")
        
        # Verify sample entries
        cursor = txn.cursor()
        cursor.first()
        
        verified = 0
        for i, (key, value) in enumerate(cursor):
            if i >= 5:  # Only check first 5
                break
            
            try:
                # Try to load as image
                img = Image.open(io.BytesIO(value))
                key_str = key.decode('utf-8')
                print(f"  ✅ {key_str[-60:]} ({img.size})")
                verified += 1
            except Exception as e:
                print(f"  ❌ Error: {e}")
        
        print(f"\nVerified {verified} sample images successfully")
    
    env.close()


def main():
    parser = argparse.ArgumentParser(
        description="Create LMDB database for MM-Eval images",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--meta_eval_path',
        default=DEFAULT_META_EVAL_PATH,
        help=f'Path to meta_eval_data folder (default: {DEFAULT_META_EVAL_PATH})'
    )
    parser.add_argument(
        '--output',
        default=DEFAULT_OUTPUT_PATH,
        help=f'Output LMDB path (default: {DEFAULT_OUTPUT_PATH})'
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='Limit number of folders to process (for testing)'
    )
    parser.add_argument(
        '--map_size_gb',
        type=int,
        default=50,
        help='LMDB map size in GB (default: 50)'
    )
    parser.add_argument(
        '--verify_only',
        action='store_true',
        help='Only verify existing LMDB, do not create'
    )
    
    args = parser.parse_args()
    
    if args.verify_only:
        verify_lmdb(args.output)
    else:
        create_lmdb(
            meta_eval_path=args.meta_eval_path,
            output_path=args.output,
            limit=args.limit,
            map_size_gb=args.map_size_gb
        )
        verify_lmdb(args.output)
    
    print(f"\n✅ Done!")


if __name__ == "__main__":
    main()

