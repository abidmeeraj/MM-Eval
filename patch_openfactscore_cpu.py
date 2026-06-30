"""
Patch OpenFactScore to support CPU-only mode
This fixes the hardcoded .to("cuda") issue in HFmodel.py
"""

import os
import sys
import torch

def patch_hfmodel():
    """Patch the HFmodel.py file to use CPU when CUDA is not available"""
    
    # Find the factscore package location
    try:
        import factscore
        factscore_path = os.path.dirname(factscore.__file__)
        hfmodel_path = os.path.join(factscore_path, "HFmodel.py")
        
        print(f"Found factscore at: {factscore_path}")
        print(f"Patching: {hfmodel_path}")
        
        if not os.path.exists(hfmodel_path):
            print(f"❌ Error: {hfmodel_path} not found!")
            return False
        
        # Read the file
        with open(hfmodel_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Backup original
        backup_path = hfmodel_path + ".backup"
        if not os.path.exists(backup_path):
            with open(backup_path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"✓ Created backup: {backup_path}")
        
        # Check if already patched
        if 'torch.cuda.is_available()' in content:
            print("✓ File already patched!")
            return True
        
        # Apply patch: Replace hardcoded "cuda" with auto-detection
        original_line = '.to("cuda")'
        
        if original_line in content:
            # Patch the line to use device auto-detection
            patched_content = content.replace(
                '.to("cuda")',
                '.to("cuda" if torch.cuda.is_available() else "cpu")'
            )
            
            # Also need to import torch if not already imported
            if 'import torch' not in patched_content:
                # Add import at the top after other imports
                lines = patched_content.split('\n')
                for i, line in enumerate(lines):
                    if line.startswith('from ') or line.startswith('import '):
                        continue
                    else:
                        lines.insert(i, 'import torch')
                        break
                patched_content = '\n'.join(lines)
            
            # Write patched version
            with open(hfmodel_path, 'w', encoding='utf-8') as f:
                f.write(patched_content)
            
            print("✓ Successfully patched HFmodel.py!")
            print("  Changed: .to('cuda') → .to('cuda' if torch.cuda.is_available() else 'cpu')")
            return True
        else:
            print(f"⚠️  Warning: Could not find '{original_line}' in file")
            print("The library may have been updated. Manual inspection needed.")
            return False
            
    except ImportError:
        print("❌ Error: factscore package not found!")
        print("Please install it first: pip install openfactscore")
        return False
    except Exception as e:
        print(f"❌ Error during patching: {e}")
        return False

if __name__ == "__main__":
    print("="*70)
    print("OpenFactScore CPU Patch")
    print("="*70)
    print()
    
    device_status = "CUDA available ✓" if torch.cuda.is_available() else "CPU only (no CUDA)"
    print(f"Current device: {device_status}")
    print()
    
    success = patch_hfmodel()
    
    print()
    print("="*70)
    if success:
        print("✓ Patch complete! You can now run evaluate_my_summaries.py on CPU")
    else:
        print("❌ Patching failed. See errors above.")
    print("="*70)
