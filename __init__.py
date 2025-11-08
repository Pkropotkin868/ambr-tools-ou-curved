import os, sys

if sys.platform == "linux":
    lib_path = os.path.join(os.getenv('HOME'),'.local','lib')
    libdistd = os.path.join(lib_path,"libdistd.so")
    libmucoeff = os.path.join(lib_path,"libmucoeff.so")
elif sys.platform == "darwin":
    lib_path = os.path.join(os.getenv('HOME'),'.local','lib')
    libdistd = os.path.join(lib_path,"libdistd.dylib")
    libmucoeff = os.path.join(lib_path,"libmucoeff.dylib")
elif sys.platform == "win32":
    lib_path = os.path.join(os.getenv('LOCALAPPDATA'),'lib')
    libdistd = os.path.join(lib_path,"distd.dll")
    libmucoeff = os.path.join(lib_path,"mucoeff.dll")
else:
    print("OS not supported")

_compute_path = os.path.join(os.path.dirname(__file__), 'compute')

### Check for presence of optional dependencies
try:
    if 'pyopencl' not in sys.modules:
        import pyopencl # pyright: ignore[reportMissingImports]
    HAS_OPENCL = True
except ImportError as err:
    HAS_OPENCL = False

try:
    if 'cupy' not in sys.modules:
        import cupy # pyright: ignore[reportMissingImports]
    HAS_CUPY = True
except ImportError as err:
    HAS_CUPY = False

try:
    if 'dpctl' not in sys.modules:
        import dpctl # pyright: ignore[reportMissingImports]
    HAS_DPCTL = True
except ImportError as err:
    HAS_DPCTL = False

try:
    if 'torch' not in sys.modules:
        import torch # pyright: ignore[reportMissingImports]
        if torch.cuda.is_available():
            torch.set_default_device('cuda')
        elif torch.backends.mps.is_available():
            torch.set_default_device('mps')
        else:
            torch.set_default_device('cpu')        
    HAS_TORCH = True
except ImportError as err:
    HAS_TORCH = False

### Import all classes to ambr main namespace
from ._array_api import *
from .modality import *
from .geometry import *
from .material import *
from .spectrum import *
from .system   import *
from .projector import *
from .simulation import *
from .regularization import *
from .reconstruction import *
from .precorrection import *
