# Neural network training
## Gradient descent
Training minimises a loss function. Backpropagation computes the gradient of the loss for every weight, and the optimizer moves the weights against it. The learning rate sets the step size: too large diverges, too small is slow. Adam adapts the step per weight.
## Activations and losses
ReLU is the usual hidden activation. Use softmax with categorical cross-entropy for one of many classes, and one sigmoid unit with binary cross-entropy for two classes.
