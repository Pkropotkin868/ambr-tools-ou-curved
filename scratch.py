# file: test_all_methods_comparison.py (Corrected)
import numpy as np
import cupy as cp
import matplotlib.pyplot as plt

# Assuming these are in your project's path
from ambr.geometry.curved_geometry_3d import CylindricalDetectorGeometry
from ambr.projector.raycast_3d import RayCast3dCu
from ambr.reconstruction.fbp import FBP

# ===================================================================
#               RUN 1: SIMULATION WITH NEAR DETECTOR
# ===================================================================

print(f"\n{'='*20} RUN 1: DETECTOR DISTANCE = 50.0 mm {'='*20}")

# --- Step 1.1: Define the Geometry Dictionary for the NEAR detector ---
geom_dict_1 = {
    "angles": np.linspace(0, 2 * np.pi, 360, endpoint=False, dtype=np.float32),
    "source": np.array([100.0, 0.0, 0.0], dtype=np.float32),
    "volsize": [128, 128, 128],
    "voxsize": [0.2, 0.2, 0.2],
    "vox_off": [-12.8, -12.8, -12.8],
    "n_u": 256,
    "n_v": 256,
    "isocenter_to_detector_dist": 50.0,
    "u_size": 80.0,
    "v_size": 80.0
}
# Correctly calculate radius based on other parameters
geom_dict_1["radius"] = geom_dict_1["source"][0] + geom_dict_1["isocenter_to_detector_dist"]

# --- Step 1.2: Instantiate the Geometry and Projector ---
cylindrical_geometry_1 = CylindricalDetectorGeometry(geom_dict_1)
projector_1 = RayCast3dCu(cylindrical_geometry_1)

# --- Step 1.3: Create a single Box Phantom (used for both runs) ---
phantom_value = 0.01
phantom = cp.zeros(cylindrical_geometry_1.volume_size, dtype=cp.float32)

box_size = 48
box_start = (128 - box_size) // 2
box_end = box_start + box_size
phantom[box_start:box_end, box_start:box_end, box_start:box_end] = phantom_value
## --- Step 1.3: Create an ASYMMETRICAL Box Phantom ---
print("Creating an asymmetrical box phantom on the GPU...")
phantom_value = 0.02
phantom = cp.zeros(cylindrical_geometry_1.volume_size, dtype=cp.float32)

# First, create the main solid box
box_size = 48
box_start = (128 - box_size) // 2
box_end = box_start + box_size
phantom[box_start:box_end, box_start:box_end, box_start:box_end] = phantom_value

# Then, immediately carve out the corner to make it asymmetrical
hole_size = 8
hole_start_x = box_end - hole_size
hole_start_y = box_end - hole_size
hole_start_z = box_end - hole_size
phantom[hole_start_x:box_end, hole_start_y:box_end, hole_start_z:box_end] = 0.0
# --- Step 1.4: Run the Simulation for the NEAR detector ---
sino_line_integral_1 = cp.zeros(cylindrical_geometry_1.projection_size, dtype=cp.float32)
projector_1.proj(phantom, sino_line_integral_1, expmin=False)

# --- Step 1.5: Perform reconstructions ---
backprojection_gpu_1 = cp.zeros(cylindrical_geometry_1.volume_size, dtype=cp.float32)
projector_1.back(backprojection_gpu_1, sino_line_integral_1, method='set')

fbp_reconstructor_1 = FBP(projector_1, sino_line_integral_1, filter="hann", cutoff_frequency=0.8)
fbp_recon_gpu_1 = fbp_reconstructor_1.recon

# ===================================================================
#               RUN 2: SIMULATION WITH FAR DETECTOR
# ===================================================================

print(f"\n{'='*20} RUN 2: DETECTOR DISTANCE = 150.0 mm {'='*20}")

# --- Step 2.1: Define Geometry & Projector for the FAR detector ---
geom_dict_2 = geom_dict_1.copy()

# Set the new distance
geom_dict_2["isocenter_to_detector_dist"] = 150.0
# CORRECTLY recalculate the radius based on the new distance
geom_dict_2["radius"] = geom_dict_2["source"][0] + geom_dict_2["isocenter_to_detector_dist"]

cylindrical_geometry_2 = CylindricalDetectorGeometry(geom_dict_2)
projector_2 = RayCast3dCu(cylindrical_geometry_2)

# --- Step 2.2: Run the Simulation for the FAR detector ---
sino_line_integral_2 = cp.zeros(cylindrical_geometry_2.projection_size, dtype=cp.float32)
projector_2.proj(phantom, sino_line_integral_2, expmin=False)

# --- Step 2.3: Perform reconstructions ---
backprojection_gpu_2 = cp.zeros(cylindrical_geometry_2.volume_size, dtype=cp.float32)
projector_2.back(backprojection_gpu_2, sino_line_integral_2, method='set')

fbp_reconstructor_2 = FBP(projector_2, sino_line_integral_2, filter="hann", cutoff_frequency=0.8)
fbp_recon_gpu_2 = fbp_reconstructor_2.recon

# ===================================================================
#               FINAL STEP: VISUALIZE FOCUSED RESULTS
# ===================================================================

print("\nTransferring all images from GPU to CPU for plotting...")
phantom_cpu = cp.asnumpy(phantom)
backprojection_1_cpu = cp.asnumpy(backprojection_gpu_1)
fbp_recon_1_cpu = cp.asnumpy(fbp_recon_gpu_1)
backprojection_2_cpu = cp.asnumpy(backprojection_gpu_2)
fbp_recon_2_cpu = cp.asnumpy(fbp_recon_gpu_2)

print("Displaying images...")
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle("Final Comparison: BP vs. FBP", fontsize=16)

phantom_center_slice_idx = 84 #box_start + box_size // 2

# --- Column Headers ---
axes[0, 0].set_title("1. Original Phantom")
axes[0, 1].set_title("2. Simple Backprojection")
axes[0, 2].set_title("3. FBP Reconstruction")

# --- ROW 1: NEAR DETECTOR ---
axes[0, 0].imshow(phantom_cpu[:, :, phantom_center_slice_idx].T, cmap='gray', origin='lower')
axes[0, 0].set_ylabel(f"Near Detector (Dist={geom_dict_1['isocenter_to_detector_dist']:.1f})", fontsize=14)
axes[0, 1].imshow(backprojection_1_cpu[:, :, phantom_center_slice_idx].T, cmap='gray', origin='lower')
axes[0, 2].imshow(fbp_recon_1_cpu[:, :, phantom_center_slice_idx].T, cmap='gray', origin='lower')

# --- ROW 2: FAR DETECTOR ---
axes[1, 0].imshow(phantom_cpu[:, :, phantom_center_slice_idx].T, cmap='gray', origin='lower')
axes[1, 0].set_ylabel(f"Far Detector (Dist={geom_dict_2['isocenter_to_detector_dist']:.1f})", fontsize=14)
axes[1, 1].imshow(backprojection_2_cpu[:, :, phantom_center_slice_idx].T, cmap='gray', origin='lower')
axes[1, 2].imshow(fbp_recon_2_cpu[:, :, phantom_center_slice_idx].T, cmap='gray', origin='lower')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

phantom_center_slice_idx = 64
#roi_mask = backprojection_2_cpu[:, :, phantom_center_slice_idx] > (phantom_value / 2)
roi_mask = phantom_cpu[:, :, phantom_center_slice_idx] > (phantom_value / 2)
mltr_mean = np.mean(fbp_recon_2_cpu[:, :, phantom_center_slice_idx][roi_mask])
mltr1_mean = np.mean(fbp_recon_1_cpu[:, :, phantom_center_slice_idx][roi_mask])

print("Sinogram 1 min/max:", float(cp.nanmin(sino_line_integral_1)),
                             float(cp.nanmax(sino_line_integral_1)))
print("Sinogram 1 NaNs:", int(cp.isnan(sino_line_integral_1).sum()))

print("Sinogram 2 min/max:", float(cp.nanmin(sino_line_integral_2)),
                             float(cp.nanmax(sino_line_integral_2)))
print("Sinogram 2 NaNs:", int(cp.isnan(sino_line_integral_2).sum()))

print("-" * 40)
print("Mean intensity inside square ROI (center slice)")
print(f"  Original phantom: {phantom_value:.6f}")
print(f"  FBP recon      : {mltr_mean:.6f}")
print(f"  FBP1 recon      : {mltr1_mean:.6f}")
print("-" * 40)