# Something I would like to note is the seg mask I chose to make this specific 3d slice was patient 22

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import measure
import os

# Patient to process
patient_id = "patient022"

# Paths
base_folder = 'C:/Users/mccannbr/Downloads/ACDC/ACDC/database/training/'
results_folder = 'C:/Users/mccannbr/Desktop/Laidlaw_Project/Results/3D_Models/'
os.makedirs(results_folder, exist_ok=True)

print(f"Processing {patient_id} for 3D reconstruction...")

# Load the segmentation mask (frame01)
patient_folder = os.path.join(base_folder, patient_id)
mask_file = os.path.join(patient_folder, f'{patient_id}_frame01_gt.nii.gz')

# Load mask
mask_img = nib.load(mask_file)
mask_data = mask_img.get_fdata()

print(f"Mask shape: {mask_data.shape}")
print(f"Unique values: {np.unique(mask_data)}")

# Segmentation labels:
# 0 = Background
# 1 = Right Ventricle (RV)
# 2 = Myocardium
# 3 = Left Ventricle (LV)

# Step 1: Extract 3D surfaces using Marching Cubes

print("\n--- Extracting 3D surfaces ---")

# Extract Left Ventricle (LV) surface
lv_mask = (mask_data == 3).astype(np.uint8)
print("Extracting LV surface...")
lv_verts, lv_faces, lv_normals, lv_values = measure.marching_cubes(lv_mask, level=0.5)

# Extract Myocardium surface
myo_mask = (mask_data == 2).astype(np.uint8)
print("Extracting Myocardium surface...")
myo_verts, myo_faces, myo_normals, myo_values = measure.marching_cubes(myo_mask, level=0.5)

# Extract Right Ventricle (RV) surface (optional)
rv_mask = (mask_data == 1).astype(np.uint8)
print("Extracting RV surface...")
rv_verts, rv_faces, rv_normals, rv_values = measure.marching_cubes(rv_mask, level=0.5)

print(f"\nLV vertices: {len(lv_verts)}, faces: {len(lv_faces)}")
print(f"Myocardium vertices: {len(myo_verts)}, faces: {len(myo_faces)}")
print(f"RV vertices: {len(rv_verts)}, faces: {len(rv_faces)}")

# Step 2: Visualize the 3D heart anatomy

print("\n--- Creating 3D visualization ---")

# Create figure with multiple views
fig = plt.figure(figsize=(20, 15))

# View 1: LV only
ax1 = fig.add_subplot(2, 3, 1, projection='3d')
lv_mesh = Poly3DCollection(lv_verts[lv_faces], alpha=0.7, facecolor='red', edgecolor='darkred')
ax1.add_collection3d(lv_mesh)
ax1.set_xlim(0, mask_data.shape[0])
ax1.set_ylim(0, mask_data.shape[1])
ax1.set_zlim(0, mask_data.shape[2])
ax1.set_title(f'{patient_id} - Left Ventricle (LV)', fontsize=14, fontweight='bold')
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_zlabel('Z')

# View 2: Myocardium only
ax2 = fig.add_subplot(2, 3, 2, projection='3d')
myo_mesh = Poly3DCollection(myo_verts[myo_faces], alpha=0.7, facecolor='yellow', edgecolor='orange')
ax2.add_collection3d(myo_mesh)
ax2.set_xlim(0, mask_data.shape[0])
ax2.set_ylim(0, mask_data.shape[1])
ax2.set_zlim(0, mask_data.shape[2])
ax2.set_title(f'{patient_id} - Myocardium', fontsize=14, fontweight='bold')
ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.set_zlabel('Z')

# View 3: RV only
ax3 = fig.add_subplot(2, 3, 3, projection='3d')
rv_mesh = Poly3DCollection(rv_verts[rv_faces], alpha=0.7, facecolor='blue', edgecolor='darkblue')
ax3.add_collection3d(rv_mesh)
ax3.set_xlim(0, mask_data.shape[0])
ax3.set_ylim(0, mask_data.shape[1])
ax3.set_zlim(0, mask_data.shape[2])
ax3.set_title(f'{patient_id} - Right Ventricle (RV)', fontsize=14, fontweight='bold')
ax3.set_xlabel('X')
ax3.set_ylabel('Y')
ax3.set_zlabel('Z')

# View 4: LV + Myocardium combined
ax4 = fig.add_subplot(2, 3, 4, projection='3d')
lv_mesh_combined = Poly3DCollection(lv_verts[lv_faces], alpha=0.8, facecolor='red', edgecolor='none')
myo_mesh_combined = Poly3DCollection(myo_verts[myo_faces], alpha=0.4, facecolor='yellow', edgecolor='none')
ax4.add_collection3d(lv_mesh_combined)
ax4.add_collection3d(myo_mesh_combined)
ax4.set_xlim(0, mask_data.shape[0])
ax4.set_ylim(0, mask_data.shape[1])
ax4.set_zlim(0, mask_data.shape[2])
ax4.set_title(f'{patient_id} - LV + Myocardium', fontsize=14, fontweight='bold')
ax4.set_xlabel('X')
ax4.set_ylabel('Y')
ax4.set_zlabel('Z')

# View 5: All structures combined
ax5 = fig.add_subplot(2, 3, 5, projection='3d')
rv_mesh_all = Poly3DCollection(rv_verts[rv_faces], alpha=0.5, facecolor='blue', edgecolor='none')
myo_mesh_all = Poly3DCollection(myo_verts[myo_faces], alpha=0.4, facecolor='yellow', edgecolor='none')
lv_mesh_all = Poly3DCollection(lv_verts[lv_faces], alpha=0.8, facecolor='red', edgecolor='none')
ax5.add_collection3d(rv_mesh_all)
ax5.add_collection3d(myo_mesh_all)
ax5.add_collection3d(lv_mesh_all)
ax5.set_xlim(0, mask_data.shape[0])
ax5.set_ylim(0, mask_data.shape[1])
ax5.set_zlim(0, mask_data.shape[2])
ax5.set_title(f'{patient_id} - Complete Heart (RV + Myo + LV)', fontsize=14, fontweight='bold')
ax5.set_xlabel('X')
ax5.set_ylabel('Y')
ax5.set_zlabel('Z')

# View 6: Rotated view of complete heart
ax6 = fig.add_subplot(2, 3, 6, projection='3d')
rv_mesh_rot = Poly3DCollection(rv_verts[rv_faces], alpha=0.5, facecolor='blue', edgecolor='none')
myo_mesh_rot = Poly3DCollection(myo_verts[myo_faces], alpha=0.4, facecolor='yellow', edgecolor='none')
lv_mesh_rot = Poly3DCollection(lv_verts[lv_faces], alpha=0.8, facecolor='red', edgecolor='none')
ax6.add_collection3d(rv_mesh_rot)
ax6.add_collection3d(myo_mesh_rot)
ax6.add_collection3d(lv_mesh_rot)
ax6.set_xlim(0, mask_data.shape[0])
ax6.set_ylim(0, mask_data.shape[1])
ax6.set_zlim(0, mask_data.shape[2])
ax6.view_init(elev=30, azim=45)  # Different viewing angle
ax6.set_title(f'{patient_id} - Rotated View', fontsize=14, fontweight='bold')
ax6.set_xlabel('X')
ax6.set_ylabel('Y')
ax6.set_zlabel('Z')

plt.tight_layout()

# Step 3: Save baseline 3D renders
output_path = os.path.join(results_folder, f'{patient_id}_3D_reconstruction.png')
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n✓ Saved 3D visualization: {output_path}")

plt.show()

print("\n" + "="*60)
print("3D reconstruction complete!")
print(f"Results saved to: {results_folder}")
print("="*60)
