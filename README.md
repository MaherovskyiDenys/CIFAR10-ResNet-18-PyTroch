# CIFAR-10 Image Classification with PyTorch (ResNet-18 from Scratch)

This is the second version of my image classifier. This time, I used a ResNet-18–style architecture to build a much deeper network and learn about skip connections.

This is a simple ResNet-18 project for educational purposes and is not meant to be a production-ready system.

## Description

In my previous project (see [here](https://github.com/MaherovskyiDenys/CIFAR10-Image-Classification-with-PyTorch-CNN-from-scratch)), I learned the basics of deeper CNN architectures.
In this version, I switched to a ResNet-18 architecture and added features such as learning rate schedulers and weight decay.
I also implemented a PyTorch-style ResNet block to better understand clean architectural design.

The addition of skip connections allows gradients to flow more easily through the network, mitigating vanishing gradient issues in deeper models.

In the [Experiments & Hyperparameter Tuning](#experiments--hyperparameter-tuning) section, I compare Adam and SGD with momentum using training curves and final outputs, which helped me better understand underfitting and overfitting behavior.

Note: I removed custom image evaluation to keep the repository focused and closer to a clean training pipeline.

## Getting Started

### Dependencies

* torch >= 2.9.1
* torchvision >= 0.24.1
* matplotlib >= 3.10.8  # to graph

### Installing

Clone the repository and navigate to the project’s root directory.

### Training the model

If the model has not been trained yet or pre-trained weights are not available, run:

```shell
python -m network.train
```

This will:

* Train the ResNet-18 on the CIFAR-10 dataset
* Save the trained model weights
* Display loss and accuracy curves after training completes

## Experiments & Hyperparameter Tuning

I tested three different optimization strategies to find the best balance between training speed and generalization.

### Experiments
Experiment 1: Adam + Exponential Decay
* Goal: High stability and fast initial convergence
* Outcome: Reached 92.81% accuracy. The curve was the smoothest, but it plateaued early as the learning rate became too small to escape local minima.
![graph](assets/graph-adam-60-0.001-ExponentialLR.png)

* Outputs are available at assets/outputs/output-adam-0.001-exponentialLR-60.txt

Experiment 2: SGD + Coarse MultiStep
* Goal: Higher generalization using Momentum and Weight Decay ($5 \times 10^{-4}$).
* Outcome: Reached 94.11%. This supports the idea that SGD often outperforms Adam in deep vision tasks when tuned correctly.
![graph](assets/graph-sgd-70-0.1-MultiStepLR.png)

* Outputs are available at assets/outputs/output-sgd-MultiStepLR-0.1-70.txt



Experiment 3: SGD + Aggressive MultiStep (Best Model)
* Goal: Frequent learning rate drops to encourage convergence into better local minima.
* Outcome: Reached 94.69%. By dropping the LR six times at [8, 20, 30, 40, 50, 55], the model underwent multiple "fine-tuning" phases, resulting in my best test performance.
![graph](assets/graph-sgd-60-0.1-MultiStepLR.png)
* Outputs are available at assets/outputs/output-sgd-MultiStepLR-0.1-60.txt


## Authors
* [Denys Maherovskyi](https://github.com/MaherovskyiDenys)

## License

This project is licensed under the MIT License - see the [LICENSE.md](LICENSE.md) file for details

## Acknowledgments

* [LR scheduler](https://machinelearningmastery.com/using-learning-rate-schedule-in-pytorch-training/)
* [GAP](https://medium.com/data-scientists-diary/how-to-apply-a-2d-average-pooling-in-pytorch-8178ea451a43)
* [Data Augmentation](https://medium.com/@BurtMcGurt/a-practical-guide-to-data-augmentation-in-pytorch-with-examples-and-visualizations-761ad5c2a903)
* [Weight Decay](https://medium.com/we-talk-data/deep-learning-basics-practical-guide-to-weight-decay-in-pytorch-d9e26fc669db)