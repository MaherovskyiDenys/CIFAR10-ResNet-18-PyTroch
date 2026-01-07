import os

def define_path() -> str:
    """
    Defines path in `network.weights` folder to '.pth' file

    :return: Path
    """

    base = os.path.dirname(__file__)
    base = os.path.dirname(base)  # /../

    filename = os.path.join(base, r"weights/cifar-10.pth")

    return filename