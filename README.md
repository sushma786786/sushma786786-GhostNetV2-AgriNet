# GhostNetV2-AgriNet

An ultra-lightweight deep learning framework for leaf disease and pest infestation classification using GhostNetV2-inspired blocks, attention refinement, and multi-scale feature fusion.

## Highlights

- Lightweight GhostNetV2-style feature extraction
- Channel and spatial attention module
- Multi-scale feature fusion head
- Focal loss with label smoothing
- Training, evaluation, prediction, and result-export scripts
- GitHub-ready research repository structure

## Repository Structure

```text
GhostNetV2-AgriNet/
├── assets/
├── configs/
├── data/
├── docs/
├── figures/
├── models/
├── notebooks/
├── output/
│   ├── logs/
│   └── trained_models/
├── results/
│   ├── confusion_matrix/
│   ├── plots/
│   └── predictions/
├── scripts/
├── src/
├── tests/
├── README.md
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── .gitignore
```

## Dataset Format

Place your dataset in ImageFolder format:

```text
data/
├── train/
│   ├── class_1/
│   └── class_2/
├── val/
│   ├── class_1/
│   └── class_2/
└── test/
    ├── class_1/
    └── class_2/
```

## Installation

```bash
git clone https://github.com/sushma_13/GhostNetV2-AgriNet.git
cd GhostNetV2-AgriNet
pip install -r requirements.txt
```

## Training

```bash
python src/train.py --data_dir data --epochs 30 --batch_size 32 --num_classes 423
```

## Evaluation

```bash
python src/evaluate.py --data_dir data --checkpoint output/trained_models/best_model.pth --num_classes 423
```

## Prediction

```bash
python src/predict.py --image_path sample_leaf.jpg --checkpoint output/trained_models/best_model.pth --num_classes 423
```

## Results

| Model | Accuracy (%) | F1-score (%) | Parameters (M) | FLOPs (G) |
|---|---:|---:|---:|---:|
| VGG16 | 92.1 | 90.5 | 138 | 15.5 |
| VGG19 | 94.0 | 92.0 | 144 | 19.6 |
| InceptionV3 | 91.3 | 89.8 | 24 | 5.7 |
| Xception | 92.8 | 91.0 | 22.9 | 8.4 |
| GhostNetV2-AgriNet | 93.5 | 92.3 | 5.2 | 1.1 |

## Citation

```bibtex
@article{jaiswal2025ghostnetv2agrinet,
  title={GhostNetV2-AgriNet: An Ultra-Lightweight Vision Model for Leaf Disease and Pest Infestation Classification},
  author={Jaiswal, Sushma and Jaiswal, Tarun},
  year={2025}
}
```

## License

This project is released under the MIT License.
