# ambr-tools
AXTI Model-Based Reconstruction tools.

## Installation
Local install for development: ```pip install --editable .```

## Requirements & usefull packages

### Python packages:

#### From conda
 - python (>= 3.10)
 - numpy (>= 1.23)
 - scipy (>= 1.9)
 - pyyaml
 - hypothesis
 - tifffile (optional)

#### From conda-forge
 - xraydb
 - einops
 - array-api-compat (>= 1.6, [Array API](https://data-apis.org/array-api/latest/) compatibility)
 - array-api-strict (used for testing strict Array API compliance)
 - cupy (for optional CUDA raytracer, check that CUDA packages match installed driver versions)
 - pyopencl (for optional OpenCL raytracer, might need one of the following two packages)
   - ocl-icd-system (only if you get the warning message after installing pyopencl)
   - ocl_icd_wrapper_apple (on macOS)

### Other requirements: 
 - Material attenuation coefficients use [libmucoeff](https://github.com/radboud-axti/mucoeff).
 - The 2D distance driven projector calls [libdistd](https://github.com/radboud-axti/distd_projector).

For Linux and macOS these libraries need to be found in ```~\.local\lib```, for Windows this is ```C:\Users\$ENV{USERNAME}\AppData\Local\lib```. In both instances these are the installation directories.

## Unit Tests
To run: ```python -m unittest discover -s tests -v```
