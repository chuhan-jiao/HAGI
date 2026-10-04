<div align="center">

<h1>HAGI++: Head-Assisted Gaze Imputation and Generation</h1>
 
<b>IEEE Transactions on Visualization and Computer Graphics</b><br>
 
<a href="https://arxiv.org/abs/2511.02468">Arxiv</a>
 
<br><br>

<h1> HAGI: Head-Assisted Gaze Imputation for Mobile Eye Trackers </h1>
    
**[Chuhan Jiao][4], &nbsp; [Zhiming Hu][5], &nbsp; [Andreas Bulling][6]** <br>
**ACM UIST 2025**, Busan, Republic of Korea <br>
**[[Project][2]]** **[[Paper][7]]**

</div>

----------------

<p align="center">
  <img src="assets/teaser_3-1.png" width="100%" alt="HAGI++ Overview Teaser">
</p>

<p align="center">
  <img src="assets/17518.gif" width="640" alt="Demo Preview">
</p>

## Updates

- **Dec. 11, 2025:** Initial release. 

## Getting started

1. **Clone the repository.**
   ```bash
   git clone https://git.hcics.simtech.uni-stuttgart.de/public-projects/HAGI.git
   ```
2. **Install general dependencies.**
   ```bash
   cd HAGI
   conda create -f environment.yaml -n hagi
   ```
3. **Download the preprocessed datasets.**
  Download the preprocessed datasets from [this link](https://share.cai.simtech.uni-stuttgart.de/s/ri47xbidaFyWpRo) (password: `VMAs>\t/e7'{). After downloading, extract the folders and place them inside the [datasets](./datasets/) directory.

## Training

1. **HAGI Training.**
  ```bash
    python train.py --loss_type partcial_mix --fourier --xattn
  ```
2. **HAGI++ Training.**
  Use head rotation and translation.
  ```bash
    python train.py --config base_hagi++.yaml --loss_type partcial_noise --fourier --dt
  ```  
  Use head rotation only (still achieve competitive performance).
  ```bash
    python train.py --config base_hagi++.yaml --loss_type partcial_noise --head_type Rotation --fourier --dt
  ```  
  For gaze generation (100% missing values), although previous models also works, training one without obervation masks can achieve better performance.
  ```bash
    python train.py --config base_hagi++.yaml --loss_type partcial_noise --fourier --dt --missing_ratio 1 --generation
  ```
  To train 3-point HAGI++,
  ```bash
    python train_wrist.py --config base_hagi++.yaml --loss_type partcial_noise --fourier --generation
  ```

## Inference
  We provide several pretrained checkpoints. Those trained with only head movements data are under [save/head](./save/head/) and those trained on Nymeria subset that contains wrist motions are under [save/head_wrists](./save/head_wrists/). Please change the config file, modelfolder and dataset name accordingly.
  ```bash
    python evaluate.py --config base_hagi++.yaml --modelfolder head/hagi++_imputation --dataset nymeria
  ```

## Run HAGI/HAGI++ on your own data
  We provide an example function in [preprocess_aria.py](./preprocess_aria.py) to process data captured by Meta Project Aria Glasses (Gen 1) to obtain gaze and head movements. To run this, [projectaria_tools](https://github.com/facebookresearch/projectaria_tools?tab=readme-ov-file) package is required. The function is tested with projectaria-tools 1.5.5. 

## Citation 
If you find our code useful or use it in your own projects, please cite our papers:
```
@inproceedings{jiao25_uist,
  title = {HAGI: Head-Assisted Gaze Imputation for Mobile Eye Trackers},
  author = {Jiao, Chuhan and Hu, Zhiming and Bulling, Andreas},
  year = {2025},
  pages = {1--14},
  booktitle = {Proc. ACM Symposium on User Interface Software and Technology (UIST)},
  doi = {10.1145/3746059.3747749}
}
@article{jiao2025hagi++,
  title={HAGI++: Head-Assisted Gaze Imputation and Generation},
  author={Jiao, Chuhan and Hu, Zhiming and Bulling, Andreas},
  journal={IEEE Transactions on Visualization and Computer Graphics (TVCG)},
  year={2026},
  doi={10.1109/TVCG.2026.3738876}
}
```
## Acknowledgements
We acknowledge that HAGI and HAGI++ are built upon [CSDI](https://github.com/ermongroup/CSDI). We have also incorporated and adapted components from [Motion Diffuse](https://mingyuan-zhang.github.io/projects/MotionDiffuse.html), [EgoAllo](https://egoallo.github.io/), and [SP-EyeGAN](https://github.com/aeye-lab/sp-eyegan). We thank the developers of these projects for making their code available to the community.


[2]: https://www.collaborative-ai.org/publications/jiao25_uist/
[4]: https://www.collaborative-ai.org/people/jiao/
[5]: https://zhiminghu.net/
[6]: https://www.collaborative-ai.org/people/bulling/
[7]: https://www.collaborative-ai.org/publications/jiao25_uist.pdf
[8]: https://arxiv.org/abs/2511.02468