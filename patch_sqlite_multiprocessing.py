"""
Patch OpenFactScore to Fix SQLite Multiprocessing Issue

This script patches the factscore library to fix the error:
"sqlite3.ProgrammingError: Cannot operate on a closed database."

The issue occurs because SQLite connections cannot be shared across processes/threads.
This patch ensures that database connections are recreated in each process/thread.
"""

import os
import sys
import shutil

def get_package_path():
    """Find the installed factscore package"""
    env_prefix = os.environ.get('CONDA_PREFIX') or os.environ.get('VIRTUAL_ENV')
    if not env_prefix:
        print("❌ Error: Please activate your conda/venv environment first.")
        sys.exit(1)
    
    pkg_dir = os.path.join(env_prefix, "Lib", "site-packages", "factscore")
    if not os.path.isdir(pkg_dir):
        print(f"❌ Error: factscore package not found at: {pkg_dir}")
        print(f"Looking in: {env_prefix}")
        sys.exit(1)
    
    return pkg_dir

def backup_file(filepath):
    """Create backup if it doesn't exist"""
    backup_path = filepath + ".backup_sqlite"
    if not os.path.exists(backup_path):
        shutil.copy2(filepath, backup_path)
        print(f"  ✓ Created backup: {os.path.basename(backup_path)}")
    return backup_path

def patch_retrieval_py(filepath):
    """
    Patch retrieval.py to fix SQLite multiprocessing issue.
    
    The problem is in the DB class - it opens a connection once and reuses it.
    When used across processes, the connection becomes invalid.
    
    Solution: Add a method to check and recreate the connection if needed.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Check if already patched
    if '_ensure_connection' in content:
        print("  ℹ️  Already patched (found _ensure_connection method)")
        return False
    
    original_content = content
    
    # Find the DB class __init__ method and add a connection check method
    # We'll add a new method to ensure connection is valid
    
    # Strategy: Add _ensure_connection method after __init__
    init_pattern = "def __init__(self, db_path, data_path=None):"
    
    if init_pattern in content:
        # Add the new method after __init__
        new_method = '''
    def _ensure_connection(self):
        """Ensure database connection is open. Recreate if closed."""
        try:
            # Test if connection is alive
            if self.connection is None:
                self.connection = sqlite3.connect(self.db_path, check_same_thread=False)
            else:
                # Try to execute a simple query to test connection
                self.connection.execute("SELECT 1")
        except (sqlite3.ProgrammingError, sqlite3.OperationalError):
            # Connection is dead, recreate it
            self.connection = sqlite3.connect(self.db_path, check_same_thread=False)
'''
        
        # Find where __init__ ends (next method definition)
        lines = content.split('\n')
        init_idx = -1
        insert_idx = -1
        
        for i, line in enumerate(lines):
            if init_pattern in line:
                init_idx = i
            elif init_idx != -1 and line.strip().startswith('def ') and 'def __init__' not in line:
                # Found next method after __init__
                insert_idx = i
                break
        
        if insert_idx != -1:
            # Insert new method before the next method
            lines.insert(insert_idx, new_method)
            content = '\n'.join(lines)
            print("  ✓ Added _ensure_connection() method")
        else:
            print("  ⚠️  Could not find insertion point for _ensure_connection()")
            return False
    
    # Now patch all methods that use self.connection to call _ensure_connection first
    methods_to_patch = [
        'get_text_from_title',
        'get_hyperlinks', 
        'get_all_titles',
        'num_articles'
    ]
    
    for method in methods_to_patch:
        # Find the method definition
        method_pattern = f"def {method}(self"
        if method_pattern in content:
            # Add _ensure_connection call at the start of the method
            lines = content.split('\n')
            for i, line in enumerate(lines):
                if method_pattern in line:
                    # Find the first line after the method signature
                    for j in range(i+1, len(lines)):
                        if lines[j].strip() and not lines[j].strip().startswith('#') and not lines[j].strip().startswith('"""'):
                            # Insert _ensure_connection call
                            indent = len(lines[j]) - len(lines[j].lstrip())
                            lines.insert(j, ' ' * indent + 'self._ensure_connection()')
                            print(f"  ✓ Added connection check to {method}()")
                            break
                    break
            content = '\n'.join(lines)
    
    # Also patch the connection creation in __init__ to use check_same_thread=False
    old_connect = "self.connection = sqlite3.connect(self.db_path)"
    new_connect = "self.connection = sqlite3.connect(self.db_path, check_same_thread=False)"
    
    if old_connect in content:
        content = content.replace(old_connect, new_connect)
        print("  ✓ Added check_same_thread=False to connection")
    
    # Write the patched content
    if content != original_content:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        return True
    
    return False

def patch_factscorer_py(filepath):
    """
    Patch factscorer.py to disable multiprocessing which causes SQLite issues.
    
    Change num_workers from 5 to 0 to run in single process mode.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    original_content = content
    changes_made = []
    
    # Find and replace num_workers=5 with num_workers=0
    if 'num_workers=5' in content:
        content = content.replace('num_workers=5', 'num_workers=0  # Patched: avoid SQLite multiprocessing issues')
        changes_made.append("Set num_workers=0 (disable multiprocessing)")
    
    # Also look for any other num_workers assignments
    import re
    pattern = re.compile(r'num_workers\s*=\s*[1-9]\d*')
    matches = pattern.findall(content)
    
    if matches:
        for match in matches:
            if 'num_workers=0' not in match:
                content = content.replace(match, 'num_workers=0  # Patched: avoid SQLite multiprocessing issues')
                if "Set num_workers=0" not in str(changes_made):
                    changes_made.append(f"Changed {match} to num_workers=0")
    
    # Write the patched content
    if content != original_content:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        for change in changes_made:
            print(f"  ✓ {change}")
        return True
    else:
        print("  ℹ️  No multiprocessing settings found to patch")
    
    return False

def main():
    print("="*70)
    print("OpenFactScore SQLite Multiprocessing Fix")
    print("="*70)
    print()
    print("This patch fixes the error:")
    print('  "sqlite3.ProgrammingError: Cannot operate on a closed database."')
    print()
    
    pkg_dir = get_package_path()
    print(f"Found factscore at: {pkg_dir}")
    print()
    
    files_patched = []
    
    # Patch retrieval.py
    retrieval_path = os.path.join(pkg_dir, "retrieval.py")
    if os.path.exists(retrieval_path):
        print("Patching retrieval.py:")
        backup_file(retrieval_path)
        if patch_retrieval_py(retrieval_path):
            files_patched.append("retrieval.py")
        print()
    else:
        print(f"⚠️  retrieval.py not found at {retrieval_path}")
        print()
    
    # Patch factscorer.py
    factscorer_path = os.path.join(pkg_dir, "factscorer.py")
    if os.path.exists(factscorer_path):
        print("Patching factscorer.py:")
        backup_file(factscorer_path)
        if patch_factscorer_py(factscorer_path):
            files_patched.append("factscorer.py")
        print()
    else:
        print(f"⚠️  factscorer.py not found at {factscorer_path}")
        print()
    
    print("="*70)
    print("PATCHING COMPLETE")
    print("="*70)
    
    if files_patched:
        print(f"\n✅ Successfully patched {len(files_patched)} file(s):")
        for f in files_patched:
            print(f"  - {f}")
        
        print("\n🔧 Changes made:")
        print("  1. Added connection validation to DB class")
        print("  2. Enabled check_same_thread=False for SQLite")
        print("  3. Disabled multiprocessing (num_workers=0)")
        
        print("\n⚠️  IMPORTANT:")
        print("  1. Restart any running Python processes")
        print("  2. Re-run your evaluation script:")
        print("     python evaluate_my_summaries.py")
        
        print("\n💾 Backups saved with .backup_sqlite extension")
    else:
        print("\nℹ️  All files already patched or no changes needed")

if __name__ == "__main__":
    main()
