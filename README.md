# Fashion-MNIST Classifier in PyTorch

A neural network that sorts 28×28 images of clothing into 10 classes, with a hand-written PyTorch dataset, training loop and evaluation. It also includes a small hyperparameter search with Optuna.

## Result

| | Accuracy |
|---|---|
| Training images | 94.3% |
| **Held-out images** | **88.7%** |

The gap of about 5.5 points shows some overfitting remains, even with dropout, batch normalization and weight decay.

## Data

[Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist). I split the 60,000 images in the training file into 48,000 for training and 12,000 held out for scoring. Pixel values are scaled to 0–1.

## Model

A fully connected network:

```
784 inputs
→ Linear 128 → BatchNorm → ReLU → Dropout 0.3
→ Linear 64  → BatchNorm → ReLU → Dropout 0.3
→ Linear 10
```

Trained for 100 epochs on a GPU with SGD, weight decay 1e-4 and cross-entropy loss. Average training loss fell from 0.627 to 0.258.

## Hyperparameter search

Optuna searched the number of layers, layer size, epochs, learning rate, dropout, batch size, optimizer and weight decay. It was a short search of only a few trials. The final model above was set by hand rather than taken from the search.

## Limitations and next steps

- The held-out images were also used while improving the model, so 88.7% may be slightly optimistic. The separate Fashion-MNIST test file was not used.
- The network flattens each image, so it loses the layout of the pixels. A CNN should do better.
- Next: score on the official test file, train a CNN and compare the two.

## Run it

Open `fashion_mnist_pytorch.ipynb` in Google Colab with a GPU. The data is downloaded from Kaggle.

**Known issue:** the final training section was edited after it was run. The cell defining the `neuralnetwork` class and its settings (`learning_rate`, `epochs`, data loaders) is missing, so that section does not run from a fresh start. The saved outputs are from the original run.

**Built with:** Python, PyTorch, Optuna, pandas, scikit-learn
