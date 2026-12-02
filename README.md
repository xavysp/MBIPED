# BIPED
Barcelona Images for Perceptual Edge Detection (BIPED) Dataset---descriptions.

```diff 
    We are in the second version of BIPED, termed as BIPEDv2 (This is the ultimate version of BIPED).
    We strongly suggest this last version.
```

![useful image](/figs/BIPED_banner.png)

## Dataset Generation

It contains 250 outdoor images of 1280$\times$720 pixels each. These images have been carefully annotated by experts on the computer vision field, hence no redundancy has been considered. In spite of that, all results have been cross-checked several times in order to correct possible mistakes or wrong edges by just one subject. This dataset is publicly available as a benchmark for evaluating edge detection algorithms. The generation of this dataset is motivated by the lack of edge detection datasets, actually, there is just one dataset publicly available for the edge detection task published in 2016 (MDBD: Multicue Dataset for Boundary Detection---the subset for edge detection). The level of details of the edge level annotations in the BIPED's images can be appreciated looking at the GT, see Figs above. 

BIPED dataset has 250 images in high definition. Thoses images are already split up for training and testing. 200 for training and 50 for testing.


> **License:** the dataset is available for non-commercial use ([CC BY-NC 4.0](DATASET_LICENSE.md)). The code and pretrained checkpoints are MIT licensed; please see the [License](#license) section for details.

[Download BIPED dataset here](https://drive.google.com/drive/folders/1lZuvJxL4dvhVGgiITmZsjUJPBBrFI_bM?usp=sharing)

# BIPED Data Augmentation

Once the dataset, [BIPEDv2](https://www.kaggle.com/datasets/xavysp/biped?select=BIPEDv2) is downloaded and unzipped, 
use main.py to augment BIPED images as suggest in [DexiNed paper](https://arxiv.org/pdf/1909.01955.pdf),
when the augmentation process is done your file with the list of augmentation
is also created, train_pair.lst, so you just make the following
changes then.
```
# For example if BIPED dir is in /home/user_name/datasets/BIPED
# put "/home/user_name/datasets"
BIPED_main_dir = "/home/user_name/datasets"

    python main.py

```


# License

Thank you for your interest in BIPED! To keep things clear, each part of this repository has its own license:

| What | License | Commercial use? |
|---|---|---|
| **BIPED / BIPEDv2 dataset** (images, edge annotations, augmented data, `figs/BIPED_banner.png`) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), see [`DATASET_LICENSE.md`](DATASET_LICENSE.md) | No |
| **Pretrained checkpoints** released by the authors (model weights trained on BIPED, e.g. DexiNed) | MIT, see [`LICENSE`](LICENSE) | Yes, please read the notes below |
| **Source code** (`main.py`, `data_augmentation.py`) | MIT, see [`LICENSE`](LICENSE) | Yes |

## Dataset

The BIPED dataset is freely available to academic and non-academic users for non-commercial purposes, such as academic research, teaching, scientific publications, or personal experimentation. You are welcome to use it as long as you agree to the license terms.

The images were collected for scientific and academic purposes, so we kindly ask that the dataset is not used commercially. This includes training, fine-tuning or evaluating models for commercial products or services. Please note that the MIT license of the code and checkpoints does not extend to the dataset. If you are interested in a commercial use, feel free to [get in touch](https://xavysp.github.io).

## Pretrained checkpoints

We release our checkpoints under the MIT license so that as many people as possible can benefit from them, including in commercial projects. Before using them, please keep in mind:

- The checkpoints were trained on the BIPED dataset, which contains outdoor photographs of public city spaces collected for academic research. The dataset itself remains non-commercial (CC BY-NC 4.0), so the checkpoint license does not cover the images or annotations.
- They are research models, shared "as is" and without warranty of any kind (including accuracy, fitness for a particular purpose, or non-infringement).
- If you plan to use them in a commercial product, please evaluate whether they suit your needs and comply with the laws that apply to you (for example, data-protection, privacy or AI regulations). This use is at your own discretion and responsibility, and we recommend seeking legal advice if you are unsure.
- The authors cannot accept liability for any claim, damage or other consequence arising from the use of the checkpoints.
- If the checkpoints are useful to you, we would really appreciate a citation (see *Citation*).

## Privacy and takedown

The images were taken in public outdoor areas, and people or vehicles may appear incidentally. We respect everyone's privacy, so we ask that the dataset is never used to identify, track or profile individuals.

If you appear in any image, or believe an image affects your privacy or other rights, please [contact us](https://xavysp.github.io) and we will gladly remove it as soon as possible. If an image is removed, we kindly ask users who have downloaded the dataset to delete it from their copies as well.

## Disclaimer

The dataset, checkpoints and code are shared for research purposes "as is", without warranty of any kind. The authors cannot be held liable for any claim, damages or other liability arising from their use.

If you have any questions, [don't hesitate to contact me :)](https://xavysp.github.io)

# Citation
Please cite our dataset if you find helpful,
```
@InProceedings{soria2020dexined,
    title={Dense Extreme Inception Network: Towards a Robust CNN Model for Edge Detection},
    author={Xavier Soria and Edgar Riba and Angel Sappa},
    booktitle={The IEEE Winter Conference on Applications of Computer Vision (WACV '20)},
    year={2020}
}
```

The extended version and BIPEDv2:
```
@article{soria2023dexined_ext,
title = {Dense extreme inception network for edge detection},
journal = {Pattern Recognition},
volume = {139},
pages = {109461},
year = {2023},
issn = {0031-3203},
doi = {https://doi.org/10.1016/j.patcog.2023.109461},
url = {https://www.sciencedirect.com/science/article/pii/S0031320323001619},
author = {Xavier Soria and Angel Sappa and Patricio Humanante and Arash Akbarinia},
keywords = {Edge detection, Deep learning, CNN, Contour detection, Boundary detection, Segmentation}
}
```

# Acknowledgement



