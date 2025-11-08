# file: main_script.py
import numpy as np
import cupy as cp
import matplotlib.pyplot as plt
import time

# Import the necessary classes
from ambr.geometry.curved_geometry_3d import CylindricalDetectorGeometry
from ambr.projector.raycast_3d_curved import RayCast3dCurved
from ambr.simulation.simple_shapes import SheppLogan #

# --- Step 1: Define the Geometry Dictionary ---
geom_dict = {
    "angles": np.linspace(0, 2 * np.pi, 360, endpoint=False, dtype=np.float64),
    "source": np.array([100.0, 0.0, 0.0]),
    "volsize": [256, 256, 256],
    "voxsize": [0.1, 0.1, 0.1],
    "vox_off": [-12.8, -12.8, -12.8],
    "n_u": 512,
    "n_v": 512,
    "radius": 115.0,
    "u_size": 40.0,
    "v_size": 40.0,
    "isocenter_to_detector_dist": 50.0
}

# --- Step 2: Instantiate the Geometry and Projector ---
cylindrical_geometry = CylindricalDetectorGeometry(geom_dict)
curved_projector = RayCast3dCurved(cylindrical_geometry)

# --- Step 3: Create an INDEXED Phantom ---
print("Creating Shepp-Logan phantom on the GPU...")
# First, create the indexed phantom object
phantom_obj = SheppLogan(shape=cylindrical_geometry.volume_size, namespace=cp)

# --- THE FIX ---
# Instead of converting to a physical phantom, we use the raw indexed volume directly.
# This avoids the call to .virtual_monochromatic() and the mucoeff.dll dependency.
print("Using the raw indexed phantom volume for projection.")
phantom = phantom_obj.volume #
# --- END FIX ---

# Create empty arrays on the GPU for the results
sinogram = cp.zeros(cylindrical_geometry.projection_size, dtype=cp.float32)
reconstruction = cp.zeros(cylindrical_geometry.volume_size, dtype=cp.float32)

# --- Step 4: Run and Time the Simulation ---
print("Performing forward projection...")
cp.cuda.runtime.deviceSynchronize()
start_time = time.time()
curved_projector.proj(phantom, sinogram)
cp.cuda.runtime.deviceSynchronize()
end_time = time.time()
print(f"Forward projection finished in {end_time - start_time:.2f} seconds.")

print("Performing backprojection...")
cp.cuda.runtime.deviceSynchronize()
start_time = time.time()
curved_projector.back(reconstruction, sinogram, method='set')
cp.cuda.runtime.deviceSynchronize()
end_time = time.time()
print(f"Backprojection finished in {end_time - start_time:.2f} seconds.")


# --- Step 5: VISUALIZE THE RESULTS ---
print("Transferring images from GPU to CPU for plotting...")
phantom_cpu = cp.asnumpy(phantom)
sino_cpu = cp.asnumpy(sinogram)
recon_cpu = cp.asnumpy(reconstruction)

print("Displaying images...")

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

central_slice_idx = phantom_cpu.shape[2] // 2
# The title is updated to reflect that we are viewing the indexed phantom
ax1.imshow(phantom_cpu[:, :, central_slice_idx].T, cmap='gray', origin='lower')
ax1.set_title(f"Indexed Phantom (Slice {central_slice_idx})")
ax1.set_xlabel("X-axis")
ax1.set_ylabel("Y-axis")

central_angle_idx = sino_cpu.shape[0] // 2
ax2.imshow(sino_cpu[central_angle_idx, :, :], cmap='gray')
ax2.set_title(f"Resulting Sinogram (Angle {central_angle_idx})")
ax2.set_xlabel("Detector Column (v)")
ax2.set_ylabel("Detector Row (u)")

ax3.imshow(recon_cpu[:, :, central_slice_idx].T, cmap='gray', origin='lower')
ax3.set_title(f"Final Reconstruction (Slice {central_slice_idx})")
ax3.set_xlabel("X-axis")
ax3.set_ylabel("Y-axis")

plt.tight_layout()
plt.show()