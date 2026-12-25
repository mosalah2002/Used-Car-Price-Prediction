# Computer vision with CNNs
## Convolution and pooling
Convolution layers slide small filters over an image to detect edges, textures and shapes. Pooling shrinks the feature maps and adds tolerance to small shifts.
## Transfer learning
Start from a network pretrained on ImageNet such as MobileNet, freeze its base, and train a new classification head. It needs far less data and time. Optionally unfreeze the last layers and fine-tune with a small learning rate.
