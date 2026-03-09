from typing import List, Optional

import torch
import torch.nn as nn


def MLP(dims: List[int], act: str) -> nn.Sequential:
    """
    Create a multi-layer perceptron with the given dimensions and activation function.
    """
    assert len(dims) > 1, "At least two dimensions are required to create MLP"
    in_dim = dims[0]
    layers = []
    for out_dim in dims[1:-1]:
        layers.append(nn.Linear(in_dim, out_dim))
        if act == "relu":
            layers.append(nn.ReLU())
        elif act == "relu6":
            layers.append(nn.ReLU6())
        elif act == "identity":
            pass
        else:
            raise NotImplementedError(f"Activation function {act} not implemented")
        in_dim = out_dim
    layers.append(nn.Linear(in_dim, dims[-1]))
    return nn.Sequential(*layers)


def get_network(
    name: str,
    in_dim: int = 28,
    num_class: int = -1,
    weight_path: str = "",
    device: str = "cpu",
    train: bool = False,
) -> nn.Sequential:
    """Get network with specific architecture in eval mode.

    Args:
        descriptor (str): Network architecture descriptor.
        in_dim (int, optional): Input dimension. Defaults to 28.
        num_class (int, optional): Number of output classes. Defaults to 10.
        weight_path (str, optional): Path to load model weights from. Defaults to "".
        device (str, optional): Device to load model on. Defaults to "cpu".

    Returns:
        nn.Sequential: Resulting model
    """

    model: Optional[nn.Sequential] = None

    # Dynamic MLP creation from string
    if name.startswith("relu_") or name.startswith("relu6_") or name.startswith("identity_"):
        parts = name.split("_")
        act = parts[0]
        try:
            hidden_dims = [int(d) for d in parts[1:]]
            input_dim = in_dim
            dims = [input_dim] + hidden_dims
            if num_class > 0:
                dims.append(num_class)
            else:
                dims.append(
                    dims[-1]
                )  # Default to last hidden layer size if not specified -> gives a last linear
            model = nn.Sequential(nn.Flatten(), *MLP(dims, act))
        except ValueError:
            raise ValueError(f"Invalid dynamic MLP network name: {name!r}")

    else:
        raise NotImplementedError(f"Network {name} not implemented. Use format e.g. relu_100_50")

    if len(weight_path) > 0:
        model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))

    model.to(device)
    if not train:
        model.eval()
    else:
        model.train()

    return model
