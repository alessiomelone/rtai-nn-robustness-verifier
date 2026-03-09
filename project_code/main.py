import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

from .networks import get_network
from .utils.task_parsing import Task, Task1, Task2, Task3, Task4, parse_testcase
from .utils.formula_parsing import parse as parse_formula
from .utils.deeppoly import AbstractDeepPoly
from .utils.milp import MILPEncoder, MILPVerifier
from .utils.bounds import get_boxes_from_formula

DEVICE = "cpu"

def task1(spec: Task1) -> bool:
    parsed_formula = parse_formula(spec.general_info.formula)
    # Target array: first 50 elements are lower bounds, next 50 are upper bounds
    target = np.array(spec.input.target, dtype=np.float32)

    encoder = get_network(
        spec.network.descriptor,
        in_dim=spec.input.total_num_features,
        num_class=50,  # Encoder output is always 50-dimensional
        weight_path=spec.network.weight_path,
        device=DEVICE,
    )

    x_orig = torch.tensor(spec.input.input, dtype=torch.float32)
    list_of_boxes = get_boxes_from_formula(parsed_formula, x_orig, spec.input.continuous_features)

    if not list_of_boxes:
        return False

    return MILPVerifier(
        encoder, spec.input.categorical_features, target[:50], target[50:]
    ).verify(list_of_boxes)


def task2(
    spec: Task2,
) -> bool:
    in_dim = spec.input.latent_dim
    latent_lb = torch.tensor(spec.input.box_lower, dtype=torch.float32, device=DEVICE)
    latent_ub = torch.tensor(spec.input.box_upper, dtype=torch.float32, device=DEVICE)
    center = (latent_lb + latent_ub) / 2
    classifier = get_network(
        spec.network.descriptor,
        in_dim=in_dim,
        num_class=2,
        weight_path=spec.network.weight_path,
        device=DEVICE,
    )
    center_label = torch.argmax(classifier(center.unsqueeze(0)), dim=1).item()

    # Placeholder: real verification logic goes here.

    # In particular your task is to check whether for any latent representation z' within the box
    # defined by latent_lb and latent_ub, the classifier predicts a consistent label (i.e. the label of the center point)
    # (1) We can VERIFY that it will always return a consistent label -> return true
    # (2) We cannot verify that a consistent label will be returned -> return false

    return AbstractDeepPoly(classifier, center_label).is_verified(latent_lb, latent_ub, 50)


def task3(
    spec: Task3,
) -> bool:
    """
    Task 3: Combined encoder + classifier verification.

    Verifies that for any input x' within the perturbation bounds specified by formula,
    the composed model classifier(encoder(x')) predicts a consistent label.

    Strategy:
    1. Parse formula to extract input perturbation boxes
    2. Use MILP to compute tight encoder output bounds
    3. Use DeepPoly to verify classifier consistency on the latent bounds
    """
    in_dim = spec.input.total_num_features
    encoder = get_network(
        spec.encoder.descriptor,
        in_dim=in_dim,
        num_class=50,
        weight_path=spec.encoder.weight_path,
        device=DEVICE,
    )
    classifier = get_network(
        spec.classifier.descriptor,
        in_dim=50,
        num_class=2,
        weight_path=spec.classifier.weight_path,
        device=DEVICE,
    )

    formula = spec.general_info.formula
    parsed_formula = parse_formula(formula)
    continuous_features = spec.input.continuous_features
    categorical_features = spec.input.categorical_features
    input_x = torch.tensor(spec.input.input, dtype=torch.float32, device=DEVICE)

    # Step 1: Extract input perturbation boxes from formula
    list_of_boxes = get_boxes_from_formula(parsed_formula, input_x, continuous_features)

    if not list_of_boxes:
        return False

    # Get the center label from original input through the composed model
    with torch.no_grad():
        latent_center = encoder(input_x.unsqueeze(0))
        center_label = torch.argmax(classifier(latent_center), dim=1).item()

    # Step 2: Compute tight encoder output bounds using MILP
    milp_encoder = MILPEncoder(encoder, categorical_features)
    latent_lb, latent_ub = milp_encoder.compute_output_bounds(list_of_boxes)

    # Convert to tensors for DeepPoly
    latent_lb_tensor = torch.tensor(latent_lb, dtype=torch.float32, device=DEVICE)
    latent_ub_tensor = torch.tensor(latent_ub, dtype=torch.float32, device=DEVICE)

    # Step 3: Verify classifier consistency using DeepPoly
    deeppoly = AbstractDeepPoly(classifier, center_label)
    return deeppoly.is_verified(latent_lb_tensor, latent_ub_tensor, 50)


def task4(
    spec: Task4,
) -> nn.Module:
    """
    Task 4: Adversarial training for robust encoder networks.

    Train an encoder from scratch using adversarial training so that
    the composed model (encoder + classifier) is robust to perturbations
    defined by the formula.
    """
    from .utils.adversarial import train_adversarial

    # ==========================================================================
    # PARSE INPUTS FROM SPEC
    # ==========================================================================

    # Formula string defining the perturbation neighborhood (L∞ bounds, etc.)
    formula = spec.general_info.formula
    parsed_formula = parse_formula(formula)

    # Feature indices: continuous can be perturbed, categorical must stay fixed
    continuous_features = spec.input.continuous_features  # List[int]
    categorical_features = spec.input.categorical_features  # List[List[int]] (one-hot groups)

    # Input dimension (total number of features)
    in_dim = spec.input.total_num_features

    # ==========================================================================
    # LOAD NETWORKS
    # ==========================================================================

    # Initialize encoder (untrained, will be trained)
    encoder = get_network(
        spec.input.encoder_descriptor,
        in_dim=in_dim,
        num_class=50,  # Output dimension is always 50 for encoder
        weight_path="",  # No pre-trained weights
        device=DEVICE,
        train=True,  # Enable training mode
    )

    # Load pre-trained classifier (frozen during training)
    classifier = get_network(
        spec.classifier.descriptor,
        in_dim=50,  # Classifier takes encoder output
        num_class=2,  # Binary classification
        weight_path=spec.classifier.weight_path,
        device=DEVICE,
        train=False,  # Frozen, not trained
    )

    # ==========================================================================
    # LOAD TRAINING DATASET
    # ==========================================================================

    data = np.load(spec.input.dataset_path)
    X, y = data["X"], data["y"]
    print(f"Loaded dataset from {spec.input.dataset_path} with {len(X)} samples.")

    # ==========================================================================
    # ADVERSARIAL TRAINING
    # ==========================================================================

    pgd_steps = 10
    warmup = 8
    adv_w = 0.4
    n_epochs = warmup + 50
    learning_rate = 5e-3
    categorical_samples = 30

    # Train encoder using adversarial training
    trained_encoder = train_adversarial(
        encoder=encoder,
        classifier=classifier,
        X_train=X,
        y_train=y,
        formula=parsed_formula,
        continuous_features=continuous_features,
        categorical_features=categorical_features,
        device=DEVICE,
        num_epochs=n_epochs,
        batch_size=64,
        lr=learning_rate,
        adv_weight=adv_w,
        pgd_steps=pgd_steps,
        warmup_epochs=warmup,
        categorical_samples=categorical_samples,
        time_limit=spec.general_info.time,
    )

    return trained_encoder


def main():
    # THIS FUNCTION SHOULD NOT BE CHANGED - IT DEFINES THE FORMAT WE EXPECT TO RUN YOUR CODE WITH. ALL INFORMATION ABOUT THE TASK IS PASSED VIA THE SPEC FILE.
    parser = argparse.ArgumentParser(description="RTAI25 Project - Fair Representations")
    parser.add_argument(
        "--spec",
        type=str,
        help="Path to the specification file describing the task",
    )
    args = parser.parse_args()

    spec = parse_testcase(args.spec)

    # The task itself will not see the verified field, so we remove it here (our final testcases will not even contain the field).
    # It is to aid you in developing, i.e., to compare your analysis result with the reference label.
    reference_verified = getattr(spec.general_info, "verified", None)
    if hasattr(spec.general_info, "verified"):
        spec.general_info.verified = None

    if spec.general_info.task_type in ["type1", "type2", "type3"]:
        if spec.general_info.task_type == "type1":
            result = task1(spec)  # type: ignore
        elif spec.general_info.task_type == "type2":
            result = task2(spec)  # type: ignore
        elif spec.general_info.task_type == "type3":
            result = task3(spec)  # type: ignore

        print("verified" if result else "not verified")
        if reference_verified is not None and reference_verified != result:
            print(
                f"[warning] analysis result ({result}) differs from reference verified label ({reference_verified})",
                file=sys.stderr,
            )
    elif spec.general_info.task_type == "type4":
        trained_model = task4(spec)  # type: ignore
        save_path = Path("trained_model.pth")
        torch.save(trained_model.state_dict(), save_path)
        print(f"Trained model saved to {save_path}")
    else:
        print(f"Unknown task type: {spec.general_info.type!r}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
