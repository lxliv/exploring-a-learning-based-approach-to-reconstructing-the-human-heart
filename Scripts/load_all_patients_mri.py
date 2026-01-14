import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import os


# Base path
base_folder = 'C:/Users/mccannbr/Downloads/ACDC/ACDC/database/training/'

# Patient list up until 100

patients = [
    f"patient{i:03d}" 
    for i in range(1, 101)
  ]

#for list
for patient_id in patients:
    print(f"\nProcessing {patient_id}")

    patient_folder = base_folder + patient_id + '/'

    mri_file = patient_folder + patient_id + '_4d.nii.gz'
    mask_file = patient_folder + patient_id + '_frame01_gt.nii.gz'

    # Skip if files don't exist
    if not os.path.exists(mri_file) or not os.path.exists(mask_file):
        print(f"Skipping {patient_id} (files not found)")
        continue

    # Load MRI
    mri_img = nib.load(mri_file)
    mri_data = mri_img.get_fdata()

    # Load mask
    mask_img = nib.load(mask_file)
    mask_data = mask_img.get_fdata()

    # Select slice & time frame
    time_frame = 0
    slice_num = 5

    mri_slice = mri_data[:, :, slice_num, time_frame]
    mask_slice = mask_data[:, :, slice_num]

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(mri_slice, cmap='gray')
    axes[0].set_title('MRI Slice')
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

    output_path = f'../Results/{patient_id}_slice{slice_num}_overlay.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved {output_path}")
