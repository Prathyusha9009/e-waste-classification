# E-Waste Image Classification

Classifies photos of electronic waste into 10 categories to support sorting for recycle.

live demo: https://e-waste-classification-zt9jcjmxxdcbajcckzgodz.streamlit.app/

**Classes:** Battery, Keyboard, Microwave, Mobile, Mouse, PCB, Player, Printer, Television, Washing Machine

## Approach
- EfficientNetV2B0 pretrained on ImageNet, 128×128 input
- Augmentation: flip, rotation, zoom
- Stage 1 trains the new head; stage 2 fine-tunes the upper backbone layers at a low learning rate
- Early stopping on validation loss
- Exact duplicate images across splits are removed before training

## Dataset
[E-Waste Image Dataset](https://www.kaggle.com/datasets/akshat103/e-waste-image-dataset): 3,000 images (2,400 train, 300 validation, 300 test).

## Run
```bash
pip install -r requirements.txt
unzip "E-Waste classification dataset.zip"
python train.py --data modified-dataset
python app.py
```

## Results
Run `train.py`, then copy the test accuracy here from `reports/classification_report.txt`.

![Confusion matrix](reports/confusion_matrix.png)
![Training curves](reports/training_curves.png)

## Limitations
- Any image is assigned to one of the 10 classes, even if it is not e-waste.
- The test set is small (about 30 images per class), and only byte-identical duplicates are removed.
