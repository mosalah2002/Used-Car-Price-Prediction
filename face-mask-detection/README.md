# Face Mask Detection

A convolutional neural network that classifies a face image as **with mask** or **without mask**.

**Stack:** Python, TensorFlow/Keras, OpenCV, Google Colab

## Data
[Face Mask 12K Images](https://www.kaggle.com/datasets/ashishjangra27/face-mask-12k-images-dataset):
10,000 training, 800 validation and 992 test images.

## Model
Five convolution layers and two pooling layers, followed by dense layers with dropout
(about 1.44M parameters). Flip augmentation, Adam optimizer, early stopping on validation loss
(stopped after 18 epochs).

## Results
| Split | Accuracy | Loss |
|---|---|---|
| Train | 99.4% | 0.020 |
| Test (992 images) | 98.9% | 0.058 |

![loss](assets/loss.png) ![accuracy](assets/accuracy.png)

## Run
Open `face_mask_detection.ipynb` in Google Colab with a GPU runtime. The notebook downloads the
dataset through the Kaggle API, so it asks for your own `kaggle.json` (keep that file out of the repo).

## Limitations and next steps
- It classifies cropped faces. There is no face detector or live camera yet.
- The output layer has two sigmoid units; a softmax layer or a single sigmoid unit would be the usual choice.
- Vertical flipping is not realistic for faces and could be removed from the augmentation.
- Next: transfer learning with MobileNetV2. The last cells evaluate on a second dataset and save the
  model; they have not been run yet.
