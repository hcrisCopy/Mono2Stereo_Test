# Mono2Stereo: A Benchmark and Empirical Study for Stereo Conversion
<div align="center">
 <img src="assets/imgs/logo.png" alt="logo" width="200px"> 
 <br>
 <a href='https://arxiv.org/pdf/2503.22262'><img src='https://img.shields.io/badge/arXiv-2503.22262-b31b1b.svg'></a> &nbsp;
 <a href='https://mono2stereo-bench.github.io/'><img src='https://img.shields.io/badge/Project-Page-Green'></a> &nbsp;
</div>
<div align="center">
<a href="https://song2yu.github.io/"><sup>1</sup>Songsong Yu</a> |
<a href="https://scholar.google.com/citations?hl=zh-CN&user=dEm4OKAAAAAJ&view_op=list_works"><sup>2</sup> Yuxin Chen🌟</a> |
 <a href="https://scholar.google.com/citations?user=zJvrrusAAAAJ&hl=zh-CN&oi=ao"><sup>2</sup>Zhongang Qi✉️</a> |
<a href="https://scholar.google.com/citations?user=ysXmZCMAAAAJ&hl=zh-CN&oi=ao"><sup>3</sup>Zeke Xie</a> |
<a href="https://scholar.google.com/citations?user=j1XFhSoAAAAJ&hl=zh-CN&oi=ao"><sup>1</sup>Yifan Wang</a> |
<a href="https://scholar.google.com/citations?user=EfTwkXMolscC&hl=zh-CN&oi=ao"><sup>1</sup>Lijun Wang✉️</a> |
<a href="https://scholar.google.com/citations?user=4oXBp9UAAAAJ&hl=zh-CN&oi=ao"><sup>2</sup>Ying Shan</a> |
<a href="https://scholar.google.com/citations?user=D3nE0agAAAAJ&hl=zh-CN&oi=ao"><sup>1</sup>Huchuan Lu</a>
<br>
<sup>1</sup>Dalian University of Technology 
<sup>2</sup>ARC Lab, Tencent PCG
<sup>3</sup>The Hong Kong University of Science and Technology (Guangzhou)
 <br>
CVPR 2025📖
Project Lead🌟 Corresponding Authors ✉️
</div>


<div align="left">
<br>
💡 With the rapid growth of 3D devices and a shortage of 3D content, stereo conversion is gaining attention. Recent studies have introduced pretrained Diffusion Models (DMs) for this task, but the lack of large-scale training data and comprehensive benchmarks has hindered optimal methodologies and accurate evaluation. To address these challenges, we introduce the Mono2Stereo dataset, providing high-quality training data and benchmarks. Our empirical studies reveal:
<br>
1. Existing metrics fail to focus on critical regions for stereo effects.
<br>
2.Mainstream methods face challenges in stereo effect degradation and image distortion.
<br>
We propose a new evaluation metric, Stereo Intersection-over-Union (Stereo IoU), which prioritizes disparity and correlates well with human judgments. Additionally, we introduce a strong baseline model that balances stereo effect and image quality.
</div>

<br>
<div align="center">
 <img src="assets/imgs/teaser.png" alt="teaser" width="1000px"> 
</div>

<br>

## 📢 News
2025-03-16: [Project page](https://mono2stereo-bench.github.io/) and inference code (this repository) are released.<br>
2025-02-27: Accepted to CVPR 2025. <br>


<br>

## 🛠️ Setup

The inference code was tested on:

- Python 3.8.20,  CUDA 12.1

<br>

## 📦 Usage
**Preparation**
<br>
You can download our model [weights](https://pan.baidu.com/s/12cG1_o9G8qwkQLKm7B6XNQ?pwd=phns) to perform inference.


<br>

**⚙️ Installation**

Clone the repository (requires git):

```bash
git clone https://github.com/hcrisCopy/Mono2Stereo_Test.git
cd mono2stereo
```

First, you need to download the weights of [depth anything v2-small](https://huggingface.co/spaces/LiheYoung/Depth-Anything/tree/main/checkpoints) to the 'depth/checkpoints/' folder, and also download the weights of the [dual-condition baseline model](https://pan.baidu.com/s/12cG1_o9G8qwkQLKm7B6XNQ?pwd=phns) (or from 🤗[mono2stereo.ckpt](https://huggingface.co/Two-hot/Mono2Stereo/tree/main)) to the 'checkpoint/' folder.



create a Python native virtual environment and install dependencies into it:

```bash
conda create -n stereo python=3.8 -y
conda activate stereo
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
  --index-url https://download.pytorch.org/whl/cu121 \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install -r requirements.txt
```
<br>

**🏃🏻‍♂️‍➡️ Inference**
```bash
python test.py
```
<br>

**📊 Dataset**
<br>
We provide the data processing code in data_process.py. The video data can be downloaded from this [website](https://www.3donlinefilms.com/). 
<br>
We provide [test data](https://pan.baidu.com/s/135vSm_ZqMrNA-qijVOvyhw?pwd=cej5) (or from 🤗[mono2stereo-test.zip](https://huggingface.co/Two-hot/Mono2Stereo/tree/main)) for fair comparison. Additionally, we recommend using the [Inria 3DMovies](https://www.di.ens.fr/willow/research/stereoseg/) for model testing.

<br>

## Mono2Stereo Benchmark Evaluation

This repository also includes `test_mono2stereo_dataset.py`, which evaluates Mono2Stereo on the Mono2Stereo test set with the same metric definitions used by `test_cnn.py`: PSNR, SSIM, and SIoU. The script supports single-machine multi-GPU evaluation with `torchrun`.

### 1. Prepare the test set

Download and unzip `mono2stereo-test.zip`, then place it in a directory with the following structure:

```text
SP_Data/
+-- mono2stereo-test/
    +-- subset_1/
    |   +-- left/
    |   |   +-- 000001.jpg
    |   |   +-- ...
    |   +-- right/
    |       +-- 000001.jpg
    |       +-- ...
    +-- subset_2/
    |   +-- left/
    |   +-- right/
    +-- ...
```

Each subset must contain `left/` and `right/` folders. Images with the same filename are paired automatically. If the extensions differ, the script also tries to match files by stem.

The default path used by the script is:

```text
../SP_Data/mono2stereo-test
```

You can also pass another path with `--test_data`.

### 2. Prepare weights

Place the weights as follows:

```text
Mono2Stereo-main/
+-- checkpoint/
|   +-- mono2stereo.ckpt
+-- depth/
    +-- checkpoints/
        +-- depth_anything_vits14.pth
```

The Stable Diffusion 2 base model is loaded from:

```text
sd2-community/stable-diffusion-2
```

If the model is already cached locally by Hugging Face, it will be reused automatically. Otherwise, make sure the machine can access Hugging Face or change `--sd_pretrained` to a local model directory.

### 3. Run on single-machine 8 GPUs

From the repository root, run:

```bash
torchrun --standalone --nproc_per_node=8 test_mono2stereo_dataset.py \
  --weights checkpoint/mono2stereo.ckpt \
  --depth_weights depth/checkpoints/depth_anything_vits14.pth \
  --sd_pretrained sd2-community/stable-diffusion-2 \
  --test_data ../SP_Data/mono2stereo-test \
  --output_dir ../SP_Data/test_results_mono2stereo
```

To save predicted right-view images as well, add:

```bash
--save_images
```

For a quick smoke test, run only a few samples per subset:

```bash
torchrun --standalone --nproc_per_node=8 test_mono2stereo_dataset.py \
  --weights checkpoint/mono2stereo.ckpt \
  --depth_weights depth/checkpoints/depth_anything_vits14.pth \
  --sd_pretrained sd2-community/stable-diffusion-2 \
  --test_data ../SP_Data/mono2stereo-test \
  --output_dir ../SP_Data/test_results_mono2stereo_debug \
  --max_samples 2
```

The results are written to:

```text
../SP_Data/test_results_mono2stereo/
+-- mono2stereo_evaluation_results.txt
+-- mono2stereo_metrics_summary.json
+-- mono2stereo_metrics.csv
+-- pred_right/                  # only when --save_images is used
```

The reported metrics are averaged over all samples. In multi-GPU mode, each rank evaluates a disjoint shard of the test set and rank 0 writes the final aggregated results.

### 4. Metric details

`test_mono2stereo_dataset.py` follows the metric implementation used in `test_cnn.py`.

- Inputs are resized to the evaluation resolution, default `1280x800`, before metric computation.
- Prediction, target, and left images are treated as RGB `uint8` images, but pixel differences are computed after converting to `float32`. This avoids `uint8` overflow during subtraction.
- PSNR is computed from full-image MSE:

```text
diff = pred.float32 - target.float32
mse = mean(diff ** 2)
rmse = sqrt(mse)
psnr = 20 * log10(255 / rmse)
```

If `rmse == 0`, PSNR is reported as `100.0`.

- SSIM uses `skimage.metrics.structural_similarity` with `win_size=7` and RGB channel handling. The script supports both newer `channel_axis=2` and older `multichannel=True` scikit-image APIs.
- SIoU uses the same formula as `test_cnn.py`:

```text
SIoU = 0.75 * edge_overlap(pred_edges, right_edges)
     + 0.25 * edge_overlap(abs(pred - left) > 5, abs(right - left) > 5)
```

Edges are detected with Canny thresholds `100` and `200`. If the edge union is empty, the overlap is set to `0`.

- Metrics are accumulated per subset and then averaged by sample count. In 8-GPU mode, each process computes metrics for its own shard, then the sums and counts are aggregated with `torch.distributed.all_reduce`.

<br>

## Citation

If you find this project useful, please consider citing:

```bibtex
@misc{yu2025mono2stereobenchmarkempiricalstudy,
      title={Mono2Stereo: A Benchmark and Empirical Study for Stereo Conversion}, 
      author={Songsong Yu and Yuxin Chen and Zhongang Qi and Zeke Xie and Yifan Wang and Lijun Wang and Ying Shan and Huchuan Lu},
      year={2025},
      eprint={2503.22262},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2503.22262}, 
}
```
<br>

## 🫂 Acknowledgement
We would like to express our sincere gratitude to the open-source projects [depth anything](https://github.com/LiheYoung/Depth-Anything) and [Marigold](https://github.com/prs-eth/Marigold). This project is based on their code.
