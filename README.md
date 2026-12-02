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


> **License:** the dataset is for **non-commercial use only** ([CC BY-NC 4.0](DATASET_LICENSE.md)). The code and the pretrained checkpoints are MIT (see [License](#license) for cautions).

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

This repository uses **different licenses for different parts**:

| What | License | Commercial use? |
|---|---|---|
| **BIPED / BIPEDv2 dataset** (images, edge annotations, augmented data, `figs/BIPED_banner.png`) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), see [`DATASET_LICENSE.md`](DATASET_LICENSE.md) | **No** |
| **Pretrained checkpoints** released by the authors (model weights trained on BIPED, e.g. DexiNed) | MIT, see [`LICENSE`](LICENSE) | Yes, **with the cautions below** |
| **Source code** (`main.py`, `data_augmentation.py`) | MIT, see [`LICENSE`](LICENSE) | Yes |

## Dataset

This Dataset is made freely available to academic and non-academic entities for non-commercial purposes such as academic research, teaching, scientific publications, or personal experimentation. Permission is granted to use the data given that you agree to our license terms. **Commercial use of the dataset is not permitted**, including using it to train, fine-tune or evaluate models for commercial products or services. The images were collected for scientific and academic purposes only. The MIT license of the code and checkpoints does **not** apply to the dataset.

## Pretrained checkpoints: cautions for commercial use

The checkpoints we release are licensed under MIT so that the community can use them as widely as possible. However, please note:

- The checkpoints were **trained on the BIPED dataset**, which consists of outdoor photographs of public city spaces collected for academic research. The dataset itself remains **non-commercial** (CC BY-NC 4.0); the MIT license of the checkpoints does not grant any right to use the images or annotations.
- The checkpoints are provided **"as is", without warranty of any kind**, including fitness for a particular purpose, accuracy, or non-infringement. They were developed and evaluated as research models only.
- **If you use the checkpoints commercially, you do so at your own risk and responsibility.** You are responsible for evaluating whether the use is appropriate for your product and compliant with the laws and regulations that apply to you (e.g. data-protection, privacy, or AI regulations in your jurisdiction). If in doubt, seek your own legal advice.
- The authors accept **no liability** for any claim, damage, or other consequence arising from the use of the checkpoints.
- Please **cite our work** (see *Citation*) when you use the checkpoints.

## Privacy and takedown

The images were captured in public outdoor areas, and people or vehicles may appear incidentally. The dataset must **not** be used to identify, track, or profile individuals. If you appear in any image, or believe any image infringes your privacy or other rights, please [contact us](https://xavysp.github.io) and we will remove it promptly. Users who have downloaded the dataset are asked to delete removed images from their copies.

## Disclaimer

The dataset, checkpoints and code are provided for research purposes "as is", without warranty of any kind. In no event shall the authors be liable for any claim, damages, or other liability arising from their use.

If you need more information, [don't hesitate to contact me :)](https://xavysp.github.io)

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



