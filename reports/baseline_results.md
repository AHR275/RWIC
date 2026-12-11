# Baseline Training Results

## Run summary

- **Model:** MobileNetV3 Small with ImageNet pretrained weights; backbone frozen and final classification layer trained.
- **Classes:** plastic, paper, metal, glass.
- **Device:** CPU.
- **Seed:** 42.
- **Training:** 5 epochs, batch size 32, learning rate 0.001, weight decay 0.0001.
- **Selected checkpoint:** epoch 5, selected by validation accuracy.
- **Data split:** 1,389 train / 297 validation / 301 test images.

| Split | Plastic | Paper | Metal | Glass | Total |
|---|---:|---:|---:|---:|---:|
| Train | 337 | 415 | 287 | 350 | 1,389 |
| Validation | 72 | 89 | 61 | 75 | 297 |
| Test | 73 | 90 | 62 | 76 | 301 |

## Held-out test results

- **Accuracy:** 85.7% (258 / 301).
- **Cross-entropy loss:** 0.3864.

| Class | Precision | Recall | F1 | Test examples |
|---|---:|---:|---:|---:|
| Plastic | 0.879 | 0.795 | 0.835 | 73 |
| Paper | 0.904 | 0.944 | 0.924 | 90 |
| Metal | 0.828 | 0.855 | 0.841 | 62 |
| Glass | 0.805 | 0.816 | 0.810 | 76 |

Confusion matrix below uses actual classes as rows and predicted classes as columns, ordered plastic, paper, metal, glass:

| Actual \\ Predicted | Plastic | Paper | Metal | Glass |
|---|---:|---:|---:|---:|
| Plastic | 58 | 3 | 3 | 9 |
| Paper | 4 | 85 | 0 | 1 |
| Metal | 0 | 4 | 53 | 5 |
| Glass | 4 | 2 | 8 | 62 |

## Interpretation and limits

Paper is the strongest class in this run. Glass has the lowest F1, with eight glass test images predicted as metal and five as plastic. The next model iteration should inspect these errors and more varied glass examples before deciding whether to unfreeze part of the backbone or tune augmentation.

These numbers describe one held-out split of the resized [TrashNet dataset](https://github.com/garythung/trashnet). Its images use controlled backgrounds, so this result does not establish performance on arbitrary real-world photos or local recycling rules. Keep the test split untouched during further tuning and report any later evaluation separately.

The selected model checkpoint is stored at `models/best_model.pt` and committed for Docker/Render deployment. Detailed machine-readable results and epoch history are generated under `reports/generated/` and remain excluded from Git. The configuration is tracked in `configs/train.yaml`.
