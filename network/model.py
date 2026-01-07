import torch
from torch import nn
from datetime import datetime

# Hints
from torch.optim import Optimizer
from torch.utils.data import DataLoader

# Utils
from network.utils.plot import loss_acc_plot
from network.utils.dataclasses import EpochMetrics
from network.utils.paths import define_path
from network.utils.resnet import ResBlock

# LR scheduler
from torch.optim.lr_scheduler import MultiStepLR

class ResNet18(nn.Module):
    def __init__(self, lr: float = 0.1, epochs: int = 60):
        super().__init__()

        # Hyperparams
        self.lr = lr
        self.epochs = epochs

        # Convolutional
        self.conv = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # ResNet-18 blocks
        self.block1 = ResBlock(64, 64, stride=1)
        self.block1_1 = ResBlock(64, 64)

        self.block2 = ResBlock(64, 128, stride=2)
        self.block2_1 = ResBlock(128, 128)

        self.block3 = ResBlock(128, 256, stride=2)
        self.block3_1 = ResBlock(256, 256)

        self.block4 = ResBlock(256, 512, stride=2)
        self.block4_1 = ResBlock(512, 512)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))  # GAP

        self.flatten = nn.Flatten()

        self.fc = nn.Linear(512, 10)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        self.path = define_path()

    def train_model(self, train_loader: DataLoader, test_loader: DataLoader, loss_func: nn.Module,
                    optimizer: Optimizer) -> None:
        """
        Trains the model using `self._run_epoch` n epochs on given datasets [train_loader, test_loader]

        Every 2 epochs will print mean loss and mean accuracy (%) for both datasets per epoch

        LR scheduler(MultiStepLR) will adjust the learning rate during training, with setting milestones=[8, 20, 30, 40, 50, 55] and gamma=0.5

        Every epoch collect the output per epoch for each dataset,
        Graphs for both datasets using matplotlib after training is done

        :param train_loader: Train Dataset dtype: DataLoader
        :param test_loader: Test Dataset dtype: DataLoader
        :param loss_func: Loss function
        :param optimizer: Optimizer
        :return: None, shows loss/accuracy/epoch graph
        """

        timer = datetime.now()

        # Collect plt params
        train_metrics = []
        test_metrics = []

        # LR Scheduler
        scheduler = MultiStepLR(optimizer, milestones=[8, 20, 30, 40, 50, 55], gamma=0.5)

        for epoch in range(self.epochs):
            # Train dataset
            train_output = self._run_epoch(train_loader, loss_func, optimizer=optimizer)
            train_metrics.append(train_output)

            # Test dataset
            test_output = self._run_epoch(test_loader, loss_func)
            test_metrics.append(test_output)

            # Printing stats every 2 epochs
            if epoch % 2 == 0:
                train_time = datetime.now() - timer

                train_output_accuracy = train_output.accuracy * 100
                test_output_accuracy = test_output.accuracy * 100

                print(f"Epoch {epoch} | "
                      f"Time: {train_time} | "
                      f"Train Loss: {train_output.loss:.4f} | "
                      f"Test Loss: {test_output.loss:.4f} | "
                      f"Train Acc: {train_output_accuracy:.2f}% | "
                      f"Test Acc: {test_output_accuracy:.2f}% | "
                      f"Gaps: {abs(train_output.loss - test_output.loss):.4f} / ~{abs(train_output_accuracy - test_output_accuracy):.2f}% | "
                      f"Learning rate: {scheduler.get_last_lr()[0]:.6f}")

            scheduler.step()  # After each epoch

        # Plotting
        loss_acc_plot(train_metrics, test_metrics)

    def forward(self, x: torch.Tensor):
        c = self.conv(x)

        # Block 1.0
        b1 = self.block1(c)
        b1 = self.block1_1(b1)

        # Block 2.0
        b2 = self.block2(b1)
        b2 = self.block2_1(b2)

        # Block 3.0
        b3 = self.block3(b2)
        b3 = self.block3_1(b3)

        # Block 4.0
        b4 = self.block4(b3)
        b4 = self.block4_1(b4)

        # GAP
        pool = self.pool(b4)

        f = self.flatten(pool)

        # FC
        logits = self.fc(f)
        return logits

    def _run_epoch(self, dataloader: DataLoader, loss_func: nn.Module, optimizer: Optimizer | None = None) -> EpochMetrics:
        """
        Internal function to run a single epoch through the model automatically sets model to outputs mode if optimizer is used else eval mode

        Runs through a given dataset using a DataLoader and computes loss using given loss func
        Backprop the model using given optimizer if specified

        :param dataloader: Test Dataset dtype: DataLoader
        :param loss_func: Loss function
        :param optimizer: Optimizer
        :return: Dataclass with metrics
        """

        is_train = optimizer is not None

        if is_train:
            self.train()
        else:
            self.eval()

        correct = 0
        total = 0
        total_loss = 0.0

        context = torch.enable_grad() if is_train else torch.no_grad()

        with (context):
            for data, label in dataloader:
                data = data.to(self.device)
                label = label.to(self.device).long()

                logits = self(data)
                loss = loss_func(logits, label)

                if is_train:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                predicted = logits.argmax(dim=1)

                correct += (predicted == label).sum().item()
                total += label.size(0)
                total_loss += loss.item()

            return EpochMetrics(
                total_loss / len(dataloader),
                correct / total,
                correct,
                total
            )

    def load_state(self) -> bool:
        """
        Loads model parameters from `self.path` if available
        """
        try:
            params = torch.load(self.path, map_location=self.device)
            self.load_state_dict(params)

            return True

        except FileNotFoundError as err:
            print("Model has not been trained or saved yet")
            raise FileNotFoundError

    def save_state(self) -> None:
        """
        Saves model parameters to `self.path` when called
        """
        params = self.state_dict()
        torch.save(params, self.path)