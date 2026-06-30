#!/usr/bin/env python3
"""
Download OpenFactScore Demo Files

This script downloads the required demo files for OpenFactScore's Atomic Fact Generation (AFG).
The demos contain few-shot learning examples that teach the LLM how to break down summaries
into atomic facts.

Requirements:
    - gdown package (pip install gdown)
    - Internet connection
    - Write access to cache directory

Usage:
    python3 download_factscore_demos.py
    python3 download_factscore_demos.py --cache-dir /custom/path
"""

import os
import sys
import json
import argparse
import subprocess
from pathlib import Path


def load_config(config_file="configurations.json"):
    """Load cache directory from configuration file."""
    if not os.path.exists(config_file):
        print(f"⚠️  Configuration file not found: {config_file}")
        return None
    
    try:
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        cache_dir = config.get('hpc', {}).get('cache_directory')
        if cache_dir:
            print(f"✅ Loaded cache directory from config: {cache_dir}")
            return cache_dir
        else:
            print(f"⚠️  No cache_directory found in config")
            return None
    
    except Exception as e:
        print(f"❌ Error reading config file: {e}")
        return None


def check_gdown_installed():
    """Check if gdown is installed, offer to install if not."""
    try:
        import gdown
        print("✅ gdown package is already installed")
        return True
    except ImportError:
        print("⚠️  gdown package not found")
        response = input("   Would you like to install gdown? (y/n): ").strip().lower()
        
        if response == 'y':
            print("📦 Installing gdown...")
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown"])
                print("✅ gdown installed successfully")
                return True
            except subprocess.CalledProcessError as e:
                print(f"❌ Failed to install gdown: {e}")
                return False
        else:
            print("❌ gdown is required to download demo files")
            print("   Install it with: pip install gdown")
            return False


def download_demos(cache_dir, force=False):
    """
    Download OpenFactScore demo files.
    
    Args:
        cache_dir: Base cache directory (e.g., ./.cache/huggingface)
        force: If True, re-download even if files exist
    
    Returns:
        bool: True if successful, False otherwise
    """
    # Construct factscore demos directory
    demos_dir = Path(cache_dir) / "factscore" / "demos"
    demos_file = demos_dir / "demons.json"
    
    print(f"\n📁 Target directory: {demos_dir}")
    print(f"📄 Target file: {demos_file}")
    
    # Check if demos already exist
    if demos_file.exists() and not force:
        print(f"\n✅ Demo files already exist at: {demos_file}")
        print(f"   File size: {demos_file.stat().st_size / 1024:.2f} KB")
        response = input("   Re-download anyway? (y/n): ").strip().lower()
        if response != 'y':
            print("   Skipping download")
            return True
    
    # Create directory if it doesn't exist
    print(f"\n📂 Creating directory: {demos_dir}")
    demos_dir.mkdir(parents=True, exist_ok=True)
    
    # Google Drive file ID for OpenFactScore demos
    # Source: https://github.com/lflage/OpenFActScore and https://github.com/shmsw25/FActScore
    GOOGLE_DRIVE_ID = "1IseEAflk1qqV0z64eM60Fs3dTgnbgiyt"
    
    print(f"\n⬇️  Downloading demos.zip from Google Drive...")
    print(f"   File ID: {GOOGLE_DRIVE_ID}")
    
    try:
        import gdown
        
        # Download to temporary location
        temp_zip = Path(cache_dir) / "demos_temp.zip"
        
        print(f"\n📥 Downloading to: {temp_zip}")
        gdown.download(id=GOOGLE_DRIVE_ID, output=str(temp_zip), quiet=False)
        
        if not temp_zip.exists():
            print(f"❌ Download failed - file not found at {temp_zip}")
            return False
        
        print(f"✅ Downloaded: {temp_zip.stat().st_size / (1024*1024):.2f} MB")
        
        # Extract the zip file
        print(f"\n📦 Extracting to: {cache_dir}/factscore/")
        
        import zipfile
        with zipfile.ZipFile(temp_zip, 'r') as zip_ref:
            zip_ref.extractall(Path(cache_dir) / "factscore")
        
        print("✅ Extraction complete")
        
        # Clean up zip file
        print(f"\n🗑️  Removing temporary file: {temp_zip}")
        temp_zip.unlink()
        
        # Verify extraction
        if demos_file.exists():
            print(f"\n✅ SUCCESS! Demo files installed at:")
            print(f"   {demos_file}")
            print(f"   File size: {demos_file.stat().st_size / 1024:.2f} KB")
            
            # List all files in demos directory
            print(f"\n📋 Files in demos directory:")
            for file in demos_dir.iterdir():
                size_kb = file.stat().st_size / 1024
                print(f"   - {file.name} ({size_kb:.2f} KB)")
            
            return True
        else:
            print(f"\n❌ ERROR: demos.json not found after extraction")
            print(f"   Expected at: {demos_file}")
            print(f"\n   Contents of {demos_dir}:")
            for item in demos_dir.iterdir():
                print(f"   - {item}")
            return False
    
    except Exception as e:
        print(f"\n❌ Error during download/extraction: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_installation(cache_dir):
    """Verify that all required files are present."""
    print(f"\n🔍 Verifying installation...")
    
    factscore_dir = Path(cache_dir) / "factscore"
    demos_dir = factscore_dir / "demos"
    demos_file = demos_dir / "demons.json"
    
    all_good = True
    
    # Check demos directory
    if demos_dir.exists():
        print(f"✅ Demos directory exists: {demos_dir}")
    else:
        print(f"❌ Demos directory missing: {demos_dir}")
        all_good = False
    
    # Check demons.json
    if demos_file.exists():
        size = demos_file.stat().st_size
        print(f"✅ demons.json exists: {demos_file} ({size / 1024:.2f} KB)")
        
        # Try to load it as JSON to verify it's valid
        try:
            with open(demos_file, 'r') as f:
                data = json.load(f)
            print(f"   Valid JSON with {len(data)} entries")
        except Exception as e:
            print(f"⚠️  Warning: Could not parse demons.json: {e}")
    else:
        print(f"❌ demons.json missing: {demos_file}")
        all_good = False
    
    # Check for other demo files
    if demos_dir.exists():
        demo_files = list(demos_dir.glob("*.json"))
        if demo_files:
            print(f"\n📄 Found {len(demo_files)} demo files:")
            for f in demo_files:
                print(f"   - {f.name}")
    
    return all_good


def main():
    parser = argparse.ArgumentParser(
        description="Download OpenFactScore demo files for Atomic Fact Generation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download to cache directory from configurations.json
  python3 download_factscore_demos.py

  # Download to custom directory
  python3 download_factscore_demos.py --cache-dir ./.cache/huggingface

  # Force re-download even if files exist
  python3 download_factscore_demos.py --force

Note:
  This script downloads demos.zip (~few MB) from Google Drive.
  The demos contain few-shot examples for the Atomic Fact Generator.
  These files are REQUIRED for OpenFactScore to function.
        """
    )
    
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Cache directory (default: read from configurations.json)"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="configurations.json",
        help="Configuration file path (default: configurations.json)"
    )
    
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if files already exist"
    )
    
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify installation, don't download"
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("OpenFactScore Demo Files Downloader")
    print("=" * 70)
    
    # Determine cache directory
    if args.cache_dir:
        cache_dir = args.cache_dir
        print(f"\n📂 Using cache directory from command line: {cache_dir}")
    else:
        cache_dir = load_config(args.config)
        if not cache_dir:
            print(f"\n⚠️  No cache directory specified")
            print(f"   Using fallback: ~/.cache")
            cache_dir = os.path.expanduser("~/.cache")
    
    # Verify directory exists
    cache_path = Path(cache_dir)
    if not cache_path.exists():
        print(f"\n❌ ERROR: Cache directory does not exist: {cache_dir}")
        print(f"   Please create it first or specify a valid directory")
        sys.exit(1)
    
    # Verify-only mode
    if args.verify_only:
        success = verify_installation(cache_dir)
        sys.exit(0 if success else 1)
    
    # Check for gdown
    if not check_gdown_installed():
        sys.exit(1)
    
    # Download demos
    print(f"\n{'=' * 70}")
    success = download_demos(cache_dir, force=args.force)
    
    if success:
        # Verify installation
        print(f"\n{'=' * 70}")
        verify_installation(cache_dir)
        
        print(f"\n{'=' * 70}")
        print("✅ Demo files installation complete!")
        print("=" * 70)
        print("\nYou can now run OpenFactScore evaluations.")
        print("The Atomic Fact Generator will use these demos for few-shot learning.")
        sys.exit(0)
    else:
        print(f"\n{'=' * 70}")
        print("❌ Demo files installation failed!")
        print("=" * 70)
        print("\nTroubleshooting:")
        print("1. Check your internet connection")
        print("2. Verify you have write access to the cache directory")
        print("3. Try running with --force flag")
        print("4. Check the Google Drive link is still valid")
        sys.exit(1)


if __name__ == "__main__":
    main()

