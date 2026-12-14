# HCG-MoE

[AAAI2027] PyTorch implementation of **HCG-MoE: A Harsanyi Coalition Game Framework for Multimodal Sentiment Analysis**.

![HCG-MoE framework overview](assets/hcg-moe-framework.png)

## Quick Start

From the repository root, install the dependencies in a Python 3.11 environment.

```bash
python -m pip install -r requirements.txt
```

Download `MOSI/Processed/unaligned_50.pkl` from the [MMSA Google Drive folder](https://drive.google.com/drive/folders/1A2S4pqCHryGmiqnNSPLv7rEg63WvjCSk?usp=sharing) and save it as `data/mosi/unaligned_50.pkl` relative to the repository root.

```bash
python train.py --config configs/mosi.yaml
```

## Project Structure

```text
HCG-MoE/
├── train.py           # Training and evaluation entry point
├── requirements.txt   # Python dependencies
├── configs/           # Dataset and training configurations
├── models/
│   ├── hcg_moe.py     # HCG-MoE architecture
│   └── bert.py        # BERT text encoder
├── core/              # Data loading, losses, metrics, and learning-rate scheduling
└── assets/            # Framework figure
```

## Citation

```bibtex
@inproceedings{li2027hcgmoe,
  title     = {{HCG-MoE}: A Harsanyi Coalition Game Framework for Multimodal Sentiment Analysis},
  author    = {Li, Zhe and Liu, Wei and Wan, Yongyi and Yan, Hao and Sun, Yanpeng and Tang, Wei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
