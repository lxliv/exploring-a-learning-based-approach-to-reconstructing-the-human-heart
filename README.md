# Learning-based 3D reconstruction of the human heart

A U-Net finds the left ventricle, right ventricle and heart muscle in cardiac MRI scans,
and the result is turned into a 3D model you can rotate in a web browser.

**Why it matters:** outlining the heart's chambers when relaxed and squeezed shows how much blood it pumps
with each beat, a key measure of heart health. Doing it by hand is slow, so this project trains a model to do it.

> A student research project. Not a medical device, and not for diagnosis.

## How it works

1. **Prepare:** rescale every slice to 1.5 mm pixels, crop to 192 x 192, normalise brightness.
2. **Train:** a 2D U-Net, with patients split into training, validation and test groups.
3. **Measure:** Dice overlap, 95th percentile surface distance, and ejection fraction error.
4. **Reconstruct:** marching cubes using the real spacing between slices.

## Running it

Training runs on a free Google Colab GPU: open `notebooks/train_colab.ipynb` in
[Colab](https://colab.research.google.com) and run all cells. It asks for `heart3d.zip`, a zip of the
`heart3d` folder, and downloads the data itself.

On your own computer:

```
pip install -r requirements.txt
python -m heart3d.train --data acdc
python -m heart3d.evaluate --data acdc --model runs/best.pt
python -m heart3d.reconstruct --patient acdc/test/patient101 --model runs/best.pt
```

To check the code runs without the dataset, `python tests/make_fake_data.py fake_data`
makes simple fake scans to use as `--data fake_data`.

## Results

Patient 101 is from the test set, so the model never trained on it.
Blue is the right ventricle, red the left ventricle and orange the muscle around the left ventricle.

![MRI slices with expert labels and model predictions](docs/slices.png)

The same patient in 3D, drawn to one scale:

![3D reconstructions from expert labels and from the model](docs/heart.png)

Measured on 50 test patients that were not used in training:

| Structure | Dice (1.0 is perfect) | 95th percentile surface distance (mm) |
| --- | --- | --- |
| Right ventricle | 0.903 | 4.2 |
| Heart muscle | 0.874 | 2.5 |
| Left ventricle | 0.937 | 2.4 |

The left ventricle ejection fraction (the share of blood pumped out each beat) was off by
2.3 percentage points on average.

One training run of 100 epochs on a Colab T4 GPU. These scores are on the cropped scans described
under Data, so they should not be compared directly with results on the raw scans.

![Validation Dice during training](docs/training.png)

Scores for every test patient are in [results/scores.csv](results/scores.csv).

## Data

[ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/) (CC BY-NC-SA 4.0). The data is not part of this repository.

The notebook uses the preprocessed copy [mathpluscode/ACDC](https://huggingface.co/datasets/mathpluscode/ACDC):
1 x 1 x 10 mm voxels, cropped around the left ventricle. The official download also works.

O. Bernard et al., "Deep Learning Techniques for Automatic MRI Cardiac Multi-Structures
Segmentation and Diagnosis: Is the Problem Solved?", IEEE Transactions on Medical Imaging, 2018.

## Limitations

- ACDC labels three structures, not the whole heart: the two ventricles and the left ventricle's muscle wall.
  The atria and major blood vessels are missing, so the model does not look like a complete heart.
- The preprocessed scans are cropped using the expert's left ventricle label. This makes the task easier,
  so scores are likely to be higher than on raw scans.
- Slices are several millimetres apart, so the shape between them is estimated.
- Tested on one dataset only, so results may not carry over to other scanners or hospitals.
