# import nibabel as nib
# import numpy as np
# import matplotlib.pyplot as plt

# # Path to patient data
# patient_folder = 'C:/Users/mccannbr/Downloads/ACDC/ACDC/database/training/patient001/'
# mri_file = patient_folder + 'patient001_4d.nii.gz'

# # Load the MRI volume
# print("Loading MRI file...")
# mri_img = nib.load(mri_file)
# mri_data = mri_img.get_fdata()

# # Print information about the MRI
# print(f"MRI shape: {mri_data.shape}")
# print(f"MRI data type: {mri_data.dtype}")
# print("MRI loaded successfully!")
# # Step 4 - Load segmentation mask
# print("\n--- Loading Segmentation Mask ---")
# mask_file = patient_folder + 'patient001_frame01_gt.nii.gz'

# # Load the mask
# print("Loading mask file...")
# mask_img = nib.load(mask_file)
# mask_data = mask_img.get_fdata()

# # Print mask information
# print(f"Mask shape: {mask_data.shape}")
# print(f"Unique values in mask: {np.unique(mask_data)}")
# print("Mask loaded successfully!")

# # Steps 5 & 6 - Visualize MRI slices and overlay masks
# print("\n--- Visualizing MRI and Mask ---")

# # Select one time frame and one slice to visualize
# time_frame = 0  # First time frame
# slice_num = 5   # Middle slice (adjust if needed)

# # Get the MRI slice
# mri_slice = mri_data[:, :, slice_num, time_frame]

# # Get the corresponding mask slice
# mask_slice = mask_data[:, :, slice_num]

# # Create a figure with 3 subplots
# fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# # 1. Show MRI slice
# axes[0].imshow(mri_slice, cmap='gray')
# axes[0].set_title('MRI Slice')
# axes[0].axis('off')

# # 2. Show mask
# axes[1].imshow(mask_slice, cmap='jet')
# axes[1].set_title('Segmentation Mask')
# axes[1].axis('off')

# # 3. Overlay mask on MRI
# axes[2].imshow(mri_slice, cmap='gray')
# # Only show mask where it's not background (value > 0)
# mask_overlay = np.ma.masked_where(mask_slice == 0, mask_slice)
# axes[2].imshow(mask_overlay, cmap='jet', alpha=0.5)  # alpha=0.5 makes it transparent
# axes[2].set_title('MRI + Mask Overlay')
# axes[2].axis('off')

# plt.tight_layout()
# plt.savefig('../Results/patient001_slice5_overlay.png', dpi=150, bbox_inches='tight')
# print(f"Saved visualization to Results/patient001_slice5_overlay.png")
# plt.show()

# # The shape should be (height, width, slices, time_frames)
# # For example: (216, 256, 10, 30) means:
# # - 216 x 256 pixel images  
# # - 10 slices through the heart
# # - 30 time frames (heart beating over time)
# # ```
 
# # ### Run the script:

# # 1. **Make sure you're in the Scripts folder** in the terminal
# # 2. If not, type: `cd Scripts`
# # 3. **Run**: `python load_mri.py`

# # ### What you should see:
# # ```
# # Loading MRI file...
# # MRI shape: (216, 256, 10, 30)
# # MRI data type: float64
# # MRI loaded successfully!

# # Explanation of mask values:
# # 0 = Background
# # 1 = Right Ventricle (RV)
# # 2 = Myocardium (heart muscle)
# # 3 = Left Ventricle (LV)



import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import os

# Create Results folder if it doesn't exist
os.makedirs('../Results', exist_ok=True)

# Path to patient data
patient_folder = 'C:/Users/mccannbr/Downloads/ACDC/ACDC/database/training/patient001/'
mri_file = patient_folder + 'patient001_4d.nii.gz'

# Load the MRI volume
print("Loading MRI file...")
mri_img = nib.load(mri_file)
mri_data = mri_img.get_fdata()

# Print information about the MRI
print(f"MRI shape: {mri_data.shape}")
print(f"MRI data type: {mri_data.dtype}")
print("MRI loaded successfully!")

# Step 4 - Load segmentation mask
print("\n--- Loading Segmentation Mask ---")
mask_file = patient_folder + 'patient001_frame01_gt.nii.gz'

# Load the mask
print("Loading mask file...")
mask_img = nib.load(mask_file)
mask_data = mask_img.get_fdata()

# Print mask information
print(f"Mask shape: {mask_data.shape}")
print(f"Unique values in mask: {np.unique(mask_data)}")
print("Mask loaded successfully!")

# Explanation of mask values:
# 0 = Background
# 1 = Right Ventricle (RV)
# 2 = Myocardium (heart muscle)
# 3 = Left Ventricle (LV)

# Steps 5 & 6 - Visualize MRI slices and overlay masks
print("\n--- Visualizing MRI and Mask ---")

# Select one time frame and one slice to visualize
time_frame = 0  # First time frame
slice_num = 5   # Middle slice (adjust if needed)

# Get the MRI slice
mri_slice = mri_data[:, :, slice_num, time_frame]

# Get the corresponding mask slice
mask_slice = mask_data[:, :, slice_num]

# Create a figure with 3 subplots
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# 1. Show MRI slice
axes[0].imshow(mri_slice, cmap='gray')
axes[0].set_title('MRI Slice')
axes[0].axis('off')

# 2. Show mask
axes[1].imshow(mask_slice, cmap='jet')
axes[1].set_title('Segmentation Mask')
axes[1].axis('off')

# 3. Overlay mask on MRI
axes[2].imshow(mri_slice, cmap='gray')
# Only show mask where it's not background (value > 0)
mask_overlay = np.ma.masked_where(mask_slice == 0, mask_slice)
axes[2].imshow(mask_overlay, cmap='jet', alpha=0.5)  # alpha=0.5 makes it transparent
axes[2].set_title('MRI + Mask Overlay')
axes[2].axis('off')

plt.tight_layout()
plt.savefig('C:/Users/mccannbr/Desktop/Laidlaw_Project/Results/patient001_slice5_overlay.png', dpi=150, bbox_inches='tight')
print(f"Saved visualization to Results/patient001_slice5_overlay.png")
plt.show()
