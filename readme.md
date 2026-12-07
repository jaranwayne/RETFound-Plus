# **RETFound Plus: A Time- and Person-Sensitive Foundation Model for Disease Prediction and Risk Stratification**

Official code for the paper **[Time and person sensitive foundation model for disease prediction and risk stratification](https://www.nature.com/articles/s41746-026-02524-6)**, *npj Digital Medicine* 9, 444 (2026).

**RETFound Plus** is a time-aware and person-specific foundation model designed for disease prediction and risk stratification. It features strong transferability and interpretability, making it suitable for a wide range of medical AI applications.

---

## 📝 Key Features

- **Large-scale pretraining**: RETFound Plus is pre-trained using self-supervised learning on 1.3 million longitudinal colour fundus photographs.
- **Comprehensive validation**: Proven effective for modeling both disease incidence and progression.
- **High adaptability**: Easily transferable to custom time-to-event tasks across various clinical prediction scenarios.

---

## 🎉 Latest Updates

- 📄 **2026**: The paper is published in *npj Digital Medicine*.
- 🧠 **August 2025**: The fine-tuning code and pre-trained model weights are released.

---

## 🔧 Environment Setup

The environment below follows the one reported in the paper.

1. **Create a Conda environment**:

```bash
conda create -n rfp python=3.8.2 -y
conda activate rfp
```

2. **Install dependencies**:

```bash
pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 -f https://download.pytorch.org/whl/torch_stable.html
git clone https://github.com/jaranwayne/RETFound-Plus.git
cd RETFound-Plus
pip install -r requirements.txt
```

3. **(Optional) Check the installation**: a CPU smoke test (synthetic data, a few minutes) checks the metrics, the model, checkpoint loading and a full train → resume → eval run:

```bash
python tests/smoke_test.py                                   # add --weights ./retfound_plus.pth to also test the real weights
# or create the conda env and run the test in one step:
bash tests/setup_local_env.sh
```

---

## 🌱 Fine-Tuning RETFound Plus

### 1️⃣ Accessing Pretrained Weights

| Model Name    | Download Link | Source |
|---------------|---------------|--------|
| RETFound_Plus | [Access Here](https://drive.google.com/file/d/150SkrWO75z6evZkWCCfBtqFSHpNWuDFN/view?usp=drive_link) | [npj Digital Medicine](https://www.nature.com/articles/s41746-026-02524-6) |

---

### 2️⃣ Dataset Structure

Organize your data in the following directory format:

```
├── data_path
    ├── images/
        ├── image1.jpg
        ├── image2.jpg
        ├── ...
    ├── train.csv
    ├── val.csv
```

**Example of `train.csv`:**

| image      | tte | event |
|------------|-----|-------|
| image1.jpg | 1.7 | 1     |
| image2.jpg | 4.5 | 0     |
| image3.jpg | 3.8 | 1     |

**Example of `val.csv`:**

| image      | tte | event |
|------------|-----|-------|
| image4.jpg | 1.2 | 1     |
| image5.jpg | 2.5 | 0     |

> **Terminology**:
> - `image`: file name relative to `images/` (a column named `images` is also accepted).
> - `tte` (Time to Event): time from the baseline visit to the event or to censoring, **in years**. It must be > 0.
> - `event`: binary indicator of whether the event occurred (1 = event occurred, 0 = censored).
>
> Rows with an invalid `tte`/`event` or a missing/unreadable image are skipped with a warning.

---

### 3️⃣ Start Fine-Tuning

```bash
python -m torch.distributed.run --nproc_per_node=1 --master_port=48798 main_finetune.py \
    --batch_size 16 \
    --world_size 1 \
    --epochs 50 \
    --blr 2e-4 --layer_decay 0.65 \
    --weight_decay 0.05 --drop_path 0.2 \
    --data_path ./data_path \
    --input_size 224 \
    --eval_times 5 10 \
    --task htn_incidence \
    --finetune ./retfound_plus.pth
```

(With PyTorch ≥ 1.10 you can also use `torchrun` instead of `python -m torch.distributed.run`.)

Notes:

- **Learning rate**: `--blr` (alias `--lr`) is used directly as the peak learning rate and is **not** scaled by the batch size. The default, 2e-4, follows the paper.
- **Evaluation**: after every epoch the model is evaluated on `val.csv` in full precision. The IPCW-adjusted, truncated Harrell's C-index (risk score: the patient-specific μ) and the integrated Brier score are reported at every truncation time τ given by `--eval_times` (in years). The default is `5 10`: the results in the paper are reported at 5 years, and τ = 10 years is the default cutoff in the paper.
- **Model selection**: the epoch with the highest validation C-index at the **first** value of `--eval_times` is saved as `checkpoint-best.pth`.
- **Outputs** (in `output_dir/<task>/`): `checkpoint-best.pth`, `checkpoint-latest.pth` (full training state, used to resume), and `log.txt` (per-epoch metrics). TensorBoard logs are in `output_dir/log/`. Use `--no_savemodel` to disable saving checkpoints.
- **Resume**: add `--resume output_dir/<task>/checkpoint-latest.pth`.
- **Multi-GPU**: set `--nproc_per_node` to the number of GPUs. Add `--dist_eval` to split evaluation across GPUs. Predictions are gathered before the metrics are computed.

### 4️⃣ Evaluation Only

To evaluate a fine-tuned checkpoint on `val.csv` (for example, a copy of your test set renamed to `val.csv` in another `data_path`):

```bash
python -m torch.distributed.run --nproc_per_node=1 --master_port=48798 main_finetune.py \
    --eval \
    --resume ./output_dir/htn_incidence/checkpoint-best.pth \
    --data_path ./test_data_path \
    --input_size 224 \
    --eval_times 5 10 \
    --task htn_incidence
```

The metrics are printed and saved to `output_dir/<task>/eval_results.json`.

---

## 📃 Citation

If you find this project helpful in your research, please cite the following paper:

```bibtex
@article{wang2026retfoundplus,
  title   = {Time and person sensitive foundation model for disease prediction and risk stratification},
  author  = {Wang, Zheyuan and Zhou, Yukun and Wu, Yilan and Goh, Jocelyn Hui Lin and Zou, Ke and Guan, Zhouyu and Chen, Yibing and Yang, Gabriel Dawei and Zhang, Ping and Yin, Changchang and Ran, An Ran and Chee, Miao Li and Xue, Can Can and Soh, Zhi Da and Yew, Samantha and Fang, Danqi and Liu, Xujia and Thinggaard, Benjamin Sommer and Grauslund, Jakob and Li, Haoxuan and Jin, Yixiao and Shu, Jia and Li, Tingyao and Jiang, Nan and Chen, Tingli and Li, Huating and Wang, Xiangning and Wu, Qiang and Sabanayagam, Charumathi and Wagner, Siegfried K. and Cheung, Carol Y. and Cheng, Ching-Yu and Sheng, Bin and Wong, Tien Yin and Keane, Pearse A. and Tham, Yih-Chung},
  journal = {npj Digital Medicine},
  volume  = {9},
  pages   = {444},
  year    = {2026},
  doi     = {10.1038/s41746-026-02524-6}
}
```

---

## 📜 License

This project is released under the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license, the same license as [RETFound](https://github.com/rmaphoh/RETFound). The code and model weights may only be used for **non-commercial** purposes, with proper attribution. See [LICENSE](LICENSE) for details, including the licenses of third-party code.

---

## 🙏 Acknowledgements

This code builds on [RETFound](https://github.com/rmaphoh/RETFound), [MAE](https://github.com/facebookresearch/mae), [iBOT](https://github.com/bytedance/ibot) and [timm](https://github.com/huggingface/pytorch-image-models).
