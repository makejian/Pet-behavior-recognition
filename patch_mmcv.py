"""Patch mmcv ext_loader to handle missing compiled modules"""
import sys
from pathlib import Path

try:
    import mmcv.utils.ext_loader as ext_loader_module
    ext_loader_path = Path(ext_loader_module.__file__)
    
    # Read the current content
    content = ext_loader_path.read_text()
    
    # Check if already patched
    if 'except ModuleNotFoundError' in content:
        print("Already patched")
        sys.exit(0)
    
    # Add exception handling to load_ext function
    new_content = content.replace(
        "ext = importlib.import_module('mmcv.' + name)",
        """try:
            ext = importlib.import_module('mmcv.' + name)
        except ModuleNotFoundError:
            import warnings
            warnings.warn(f'Failed to load mmcv.{name} extension. Continuing without it.')
            return None"""
    )
    
    ext_loader_path.write_text(new_content)
    print(f"Patched {ext_loader_path}")
except Exception as e:
    print(f"Error patching: {e}")
    sys.exit(1)
