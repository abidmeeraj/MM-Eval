"""
Comprehensive CPU/GPU Auto-Detection Patch for OpenFActScore

This script patches ALL hardcoded CUDA references in the installed factscore package
to automatically detect and use CPU when CUDA is not available.

Files patched:
- factscore/HFmodel.py
- factscore/Llama3LM.py
- factscore/clm.py
- factscore/npm.py
- factscore/retrieval.py
- factscore/utils.py
"""

import os
import sys
import shutil
import re

def get_package_path():
    """Find the installed factscore package"""
    env_prefix = os.environ.get('CONDA_PREFIX') or os.environ.get('VIRTUAL_ENV')
    if not env_prefix:
        print("❌ Error: Please activate your conda/venv environment first.")
        sys.exit(1)
    
    pkg_dir = os.path.join(env_prefix, "Lib", "site-packages", "factscore")
    if not os.path.isdir(pkg_dir):
        print(f"❌ Error: factscore package not found at: {pkg_dir}")
        sys.exit(1)
    
    return pkg_dir

def backup_file(filepath):
    """Create backup if it doesn't exist"""
    backup_path = filepath + ".backup"
    if not os.path.exists(backup_path):
        shutil.copy2(filepath, backup_path)
        print(f"  ✓ Created backup: {os.path.basename(backup_path)}")
    return backup_path

def patch_file(filepath, patches):
    """Apply patches to a file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    original_content = content
    changes_made = []
    
    for old_pattern, new_code, description in patches:
        if isinstance(old_pattern, str):
            # Simple string replacement
            if old_pattern in content:
                content = content.replace(old_pattern, new_code)
                changes_made.append(description)
        else:
            # Regex replacement
            if old_pattern.search(content):
                content = old_pattern.sub(new_code, content)
                changes_made.append(description)
    
    if content != original_content:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        return changes_made
    return []

def main():
    print("="*70)
    print("OpenFActScore CPU/GPU Auto-Detection Patcher")
    print("="*70)
    
    # Check device
    try:
        import torch
        has_cuda = torch.cuda.is_available()
        device_info = "CUDA (GPU)" if has_cuda else "CPU only"
    except:
        device_info = "CPU only (torch not found)"
    
    print(f"\nCurrent device: {device_info}\n")
    
    pkg_dir = get_package_path()
    print(f"Found factscore at: {pkg_dir}\n")
    
    files_to_patch = {
        "HFmodel.py": [
            # Line 32: .to("cuda") in load_model()
            (
                '.to("cuda")',
                '.to("cuda" if torch.cuda.is_available() else "cpu")',
                "Model loading: .to('cuda') → auto-detect"
            ),
            # Line 101: .cuda() in _generate()
            (
                'torch.LongTensor([curr_input_ids]).cuda()',
                'torch.LongTensor([curr_input_ids]).to("cuda" if torch.cuda.is_available() else "cpu")',
                "Tensor creation: .cuda() → .to(device)"
            ),
            (
                'torch.LongTensor([attention_mask]).cuda()',
                'torch.LongTensor([attention_mask]).to("cuda" if torch.cuda.is_available() else "cpu")',
                "Tensor creation: .cuda() → .to(device)"
            ),
            # Line 72: torch.cuda.empty_cache() in unload_model()
            (
                'torch.cuda.empty_cache()',
                'if torch.cuda.is_available(): torch.cuda.empty_cache()',
                "Cache clearing: conditional CUDA check"
            ),
        ],
        
        "Llama3LM.py": [
            # Lines 43, 45: .to("cuda") in load_model()
            (
                re.compile(r'\.to\("cuda"\)'),
                '.to("cuda" if torch.cuda.is_available() else "cpu")',
                "Model loading: .to('cuda') → auto-detect"
            ),
            # Lines 87, 88: .cuda() in _generate()
            (
                'torch.LongTensor([curr_input_ids]).cuda()',
                'torch.LongTensor([curr_input_ids]).to("cuda" if torch.cuda.is_available() else "cpu")',
                "Tensor creation: .cuda() → .to(device)"
            ),
            (
                'torch.LongTensor([attention_mask]).cuda()',
                'torch.LongTensor([attention_mask]).to("cuda" if torch.cuda.is_available() else "cpu")',
                "Tensor creation: .cuda() → .to(device)"
            ),
            # Line 60: torch.cuda.empty_cache() in unload_model()
            (
                'torch.cuda.empty_cache()',
                'if torch.cuda.is_available(): torch.cuda.empty_cache()',
                "Cache clearing: conditional CUDA check"
            ),
        ],
        
        "clm.py": [
            # Line 31: convert_model_to_int8_on_gpu with hardcoded 'cuda'
            (
                "self.model = convert_model_to_int8_on_gpu(self.model, device='cuda')",
                "self.model = convert_model_to_int8_on_gpu(self.model, device='cuda' if torch.cuda.is_available() else 'cpu')",
                "Quantization: conditional device"
            ),
            # Line 54: .cuda() in _generate()
            (
                'torch.LongTensor([curr_input_ids]).cuda()',
                'torch.LongTensor([curr_input_ids]).to("cuda" if torch.cuda.is_available() else "cpu")',
                "Tensor creation: .cuda() → .to(device)"
            ),
        ],
        
        "npm.py": [
            # Lines 73, 74: .cuda() in encode()
            (
                'all_input_ids.cuda()',
                'all_input_ids.to("cuda" if torch.cuda.is_available() else "cpu")',
                "NPM encode: .cuda() → .to(device)"
            ),
            (
                'all_attention_mask.cuda()',
                'all_attention_mask.to("cuda" if torch.cuda.is_available() else "cpu")',
                "NPM encode: .cuda() → .to(device)"
            ),
        ],
        
        "retrieval.py": [
            # Line 141: .cuda() in load_encoder()
            (
                'encoder = encoder.cuda()',
                'encoder = encoder.to("cuda" if torch.cuda.is_available() else "cpu")',
                "Encoder: .cuda() → .to(device)"
            ),
        ],
        
        "utils.py": [
            # Line 111: Device check in convert_model_to_int8_on_gpu()
            (
                "if 'cuda' not in device:\n        raise ValueError(f\"Target device should be a gpu. Device {device} is not supported\")",
                "# Auto-detect device - allow CPU\n    if 'cuda' not in device and 'cpu' not in device:\n        raise ValueError(f\"Device must be 'cuda' or 'cpu'. Device {device} is not supported\")",
                "Quantization: allow CPU device"
            ),
        ],
    }
    
    modified_files = []
    total_changes = 0
    
    for filename, patches in files_to_patch.items():
        filepath = os.path.join(pkg_dir, filename)
        
        if not os.path.exists(filepath):
            print(f"⚠️  Skipping {filename} (not found)")
            continue
        
        print(f"Patching: {filename}")
        backup_file(filepath)
        
        changes = patch_file(filepath, patches)
        
        if changes:
            modified_files.append(filename)
            total_changes += len(changes)
            for change in changes:
                print(f"  ✓ {change}")
        else:
            print(f"  ℹ️  No changes needed (already patched or no matches)")
        
        print()
    
    print("="*70)
    print(f"PATCHING COMPLETE")
    print("="*70)
    print(f"Files modified: {len(modified_files)}")
    print(f"Total changes: {total_changes}")
    
    if modified_files:
        print("\n✅ Modified files:")
        for f in modified_files:
            print(f"  - {f}")
        
        print("\n⚠️  IMPORTANT:")
        print("1. Restart your Python process/terminal to reload the patched modules")
        print("2. Re-run your evaluation script:")
        print("   python evaluate_my_summaries.py")
    else:
        print("\nℹ️  All files already patched or no changes needed")
    
    print("\n💾 Backups created with .backup extension")
    print("   To restore: remove .backup extension and replace original files")

if __name__ == "__main__":
    main()
