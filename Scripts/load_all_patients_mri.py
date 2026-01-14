import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import os

# Base path
base_folder = 'C:/Users/mccannbr/Downloads/ACDC/ACDC/database/training/'

# Results folder - create if it doesn't exist
results_folder = 'C:/Users/mccannbr/Desktop/Laidlaw_Project/Results/'
os.makedirs(results_folder, exist_ok=True)

# Patient list up until 100
patients = [
    f"patient{i:03d}" 
    for i in range(1, 101)
]

# Counters
successful = 0
failed = 0

# For loop
for patient_id in patients:
    print(f"\nProcessing {patient_id}")
    
    try:
        patient_folder = base_folder + patient_id + '/'

        mri_file = patient_folder + patient_id + '_4d.nii.gz'
        mask_file = patient_folder + patient_id + '_frame01_gt.nii.gz'

        # Skip if files don't exist
        if not os.path.exists(mri_file) or not os.path.exists(mask_file):
            print(f"  Skipping {patient_id} (files not found)")
            failed += 1
            continue

        # Load MRI
        mri_img = nib.load(mri_file)
        mri_data = mri_img.get_fdata()

        # Load mask
        mask_img = nib.load(mask_file)
        mask_data = mask_img.get_fdata()

        # Print shape for debugging
        print(f"  MRI shape: {mri_data.shape}")

        # Select slice & time frame
        time_frame = 0
        
        # Use middle slice instead of fixed slice_num
        # This ensures we always get a valid slice
        num_slices = mri_data.shape[2]
        slice_num = num_slices // 2  # Middle slice
        
        print(f"  Using slice {slice_num} of {num_slices}")

        mri_slice = mri_data[:, :, slice_num, time_frame]
        mask_slice = mask_data[:, :, slice_num]

        # Plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(mri_slice, cmap='gray')
        axes[0].set_title(f'{patient_id} - MRI Slice')
        axes[0].axis('off')

        axes[1].imshow(mask_slice, cmap='jet')
        axes[1].set_title('Segmentation Mask')
        axes[1].axis('off')

        axes[2].imshow(mri_slice, cmap='gray')
        mask_overlay = np.ma.masked_where(mask_slice == 0, mask_slice)
        axes[2].imshow(mask_overlay, cmap='jet', alpha=0.5)
        axes[2].set_title('MRI + Mask Overlay')
        axes[2].axis('off')

        plt.tight_layout()

        output_path = os.path.join(results_folder, f'{patient_id}_slice{slice_num}_overlay.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"  ✓ Saved {patient_id}_slice{slice_num}_overlay.png")
        successful += 1
        
    except Exception as e:
        print(f"  ✗ Error processing {patient_id}: {str(e)}")
        failed += 1
        continue

print("\n" + "="*60)
print("Batch processing complete!")
print(f"  Successfully processed: {successful} patients")
print(f"  Failed: {failed} patients")
print(f"  All images saved to: {results_folder}")
print("="*60)
