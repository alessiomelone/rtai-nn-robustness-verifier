import argparse
import sys
import subprocess
import time
import itertools
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

# Import your project modules
from project_code.networks import get_network
from project_code.utils.task_parsing import parse_testcase, Task4
from project_code.utils.formula_parsing import parse as parse_formula, Formula
from project_code.utils.bounds import get_boxes_from_formula
from project_code.utils.adversarial import ConstraintsUtils

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_OUTPUT_PATH = "trained_model.pth"

def expand_categorical_variants(x: torch.Tensor, min_b: torch.Tensor, max_b: torch.Tensor, groups: list[list[int]]) -> torch.Tensor:
    """
    Generates all valid categorical variants for a single sample x.
    Copied and adapted from adversarial.py to ensure correct behavior.
    """
    # A group is mutable only if bounds are strictly [0, 1] for all its features
    # (Meaning the box allows any value for this category)
    is_mutable = lambda g: all(min_b[i] == 0.0 and max_b[i] == 1.0 for i in g)
    mutable_groups = [g for g in groups if is_mutable(g)]

    if not mutable_groups:
        return x.unsqueeze(0)

    # Generate combinations
    combos = list(itertools.product(*[range(len(g)) for g in mutable_groups]))
    
    # Safety limit to prevent OOM on massive combinations
    if len(combos) > 5000: 
        return x.unsqueeze(0)

    x_vars = x.unsqueeze(0).repeat(len(combos), 1)
    
    # Apply combinations
    for i, combo in enumerate(combos):
        for g_idx, choice_idx in enumerate(combo):
            group = mutable_groups[g_idx]
            x_vars[i, group] = 0.0
            x_vars[i, group[choice_idx]] = 1.0
            
    return x_vars

def optimize_box_subset(
    encoder: nn.Module, 
    classifier: nn.Module,
    x_sub: torch.Tensor, 
    y_sub: torch.Tensor,
    min_sub: torch.Tensor, 
    max_sub: torch.Tensor,
    continuous_mask: torch.Tensor,
    groups: list[list[int]], 
    steps: int,
    step_size: float
) -> torch.Tensor:
    """
    Runs PGD (Continuous) + Categorical Expansion on a subset of data within a specific box.
    """
    # 1. Continuous PGD
    # We assume x_sub is already a valid random initialization within the box
    x_pgd = x_sub.clone()
    
    for _ in range(steps):
        x_pgd.requires_grad = True
        logits = classifier(encoder(x_pgd))
        loss = nn.functional.cross_entropy(logits, y_sub)
        
        grad = torch.autograd.grad(loss, x_pgd)[0]
        
        with torch.no_grad():
            # Standard PGD update
            x_pgd += step_size * grad.sign() * continuous_mask
            # Project back to this specific box
            x_pgd = ConstraintsUtils.project_box(x_pgd, min_sub, max_sub)

    # 2. Categorical Expansion
    # Now that continuous features are optimized, we check all categorical neighbors
    final_x = x_pgd.clone()
    
    # We process each sample individually for expansion to keep logic simple
    # (Batching this is possible but complex due to varying combination counts)
    for i in range(len(x_sub)):
        variants = expand_categorical_variants(x_pgd[i], min_sub[i], max_sub[i], groups)
        
        if variants.shape[0] > 1:
            # Evaluate all variants
            with torch.no_grad():
                # We want to MAXIMIZE loss (find adversarial)
                v_logits = classifier(encoder(variants))
                v_loss = nn.functional.cross_entropy(v_logits, y_sub[i].repeat(len(variants)), reduction='none')
                
                best_idx = torch.argmax(v_loss)
                final_x[i] = variants[best_idx]

    return final_x

def strong_pgd_attack(
    encoder: nn.Module,
    classifier: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    formula: Formula,
    continuous_features: list[int],
    categorical_features: list[list[int]],
    num_restarts: int = 3,
    num_steps: int = 50,     # Reduced steps because we restart & expand
    step_size: float = 0.01,
) -> torch.Tensor:
    """
    Robust PGD with Random Restarts and Categorical Expansion.
    Strategy: Filter-and-Slice. Iterate over all valid boxes defined by the formula.
    """
    batch_size = x.shape[0]
    device = x.device
    
    # Track the best adversarial example found so far (maximize loss)
    best_x_adv = x.clone()
    best_loss = torch.full((batch_size,), -1e9, device=device)
    
    # Get all validity boxes from the formula
    list_of_boxes = get_boxes_from_formula(formula, x, continuous_features)
    if not list_of_boxes:
        return x.clone()

    # Mask for continuous features (for PGD)
    cont_mask = torch.zeros(x.shape[1], device=device)
    cont_mask[continuous_features] = 1.0

    for min_b, max_b in list_of_boxes:
        # 1. Identify which samples are valid for this box
        # (min <= max) checks if the box exists
        valid_mask = (min_b <= max_b).all(dim=1)
        if not valid_mask.any():
            continue
            
        # Extract subset for this box
        # We need to expand dimensions for broadcasting if necessary, but min_b is (batch, feat)
        cur_min = min_b[valid_mask]
        cur_max = max_b[valid_mask]
        cur_y = y[valid_mask]
        cur_orig = x[valid_mask]
        
        # Safe bounds for random init (handle infinities)
        safe_min = torch.where(torch.isinf(cur_min), cur_orig - 2.0, cur_min)
        safe_max = torch.where(torch.isinf(cur_max), cur_orig + 2.0, cur_max)

        # 2. Run Restarts
        for _ in range(num_restarts):
            # A. Random Initialization within this specific box
            # Continuous: uniform
            noise = torch.rand_like(cur_orig)
            x_init = safe_min + noise * (safe_max - safe_min)
            
            # Categorical: Randomly pick valid option (0 or 1)
            # If box is [0, 0] or [1, 1], it stays fixed. If [0, 1], it's random.
            for group in categorical_features:
                if not group: continue
                # Basic random initialization for categorical
                # (The expansion step later will fix this if we miss the best one)
                # For simplicity in init, we just respect the box bounds
                pass # Rely on expansion for categorical optimality
                
            # Project init to be perfectly valid in the box
            x_init = ConstraintsUtils.project_box(x_init, cur_min, cur_max)
            
            # B. Optimize (PGD + Expansion)
            x_adv_sub = optimize_box_subset(
                encoder, classifier, 
                x_init, cur_y, 
                cur_min, cur_max, 
                cont_mask, categorical_features, 
                num_steps, step_size
            )
            
            # C. Evaluation & Update Best
            with torch.no_grad():
                logits = classifier(encoder(x_adv_sub))
                loss = nn.functional.cross_entropy(logits, cur_y, reduction='none')
                
                # Update global bests
                # Map subset indices back to global indices
                global_indices = torch.where(valid_mask)[0]
                
                improved = loss > best_loss[global_indices]
                if improved.any():
                    update_idxs = global_indices[improved]
                    # We have to slice improved from the subset tensors
                    best_x_adv[update_idxs] = x_adv_sub[improved]
                    best_loss[update_idxs] = loss[improved]

    return best_x_adv

def main():
    parser = argparse.ArgumentParser(description="Train and Evaluate robustness for Task 4.")
    parser.add_argument("--spec", type=str, required=True, help="Path to the .toml specification file.")
    parser.add_argument("--skip-training", action="store_true", help="Skip training and only run evaluation.")
    parser.add_argument("--model-path", type=str, default=MODEL_OUTPUT_PATH, help="Path to the trained model.")
    parser.add_argument("--batch-size", type=int, default=64)
    # Increased defaults for robustness
    parser.add_argument("--restarts", type=int, default=3, help="PGD Restarts per box")
    parser.add_argument("--steps", type=int, default=200, help="PGD Steps")
    parser.add_argument("--step-size", type=float, default=0.05, help="PGD Step Size")
    args = parser.parse_args()

    # --- 1. Load Spec and Time Limit ---
    print("--- Loading spec file ---")
    spec: Task4 = parse_testcase(args.spec)
    time_limit = spec.general_info.time
    
    # --- 2. Training (Optional) ---
    if not args.skip_training:
        print(f"\n--- Starting training (Time limit: {time_limit}s) ---")
        training_command = [sys.executable, "-m", "project_code.main", "--spec", args.spec]
        
        start_time = time.time()
        try:
            subprocess.run(training_command, timeout=time_limit, check=True)
            print("Training finished successfully.")
        except subprocess.TimeoutExpired:
            print(f"ERROR: Training timed out after {time_limit}s.")
            sys.exit(1)
        except subprocess.CalledProcessError as e:
            print(f"ERROR: Training failed with exit code {e.returncode}.")
            sys.exit(1)
        
        print(f"Training took {time.time() - start_time:.2f} seconds.")

    # --- 3. Verify Model Exists ---
    if not Path(args.model_path).exists():
        print(f"ERROR: Model file '{args.model_path}' not found.")
        sys.exit(1)

    # --- 4. Load Components ---
    print(f"\n--- Loading components for evaluation ---")
    data = np.load(spec.input.dataset_path)
    X, y = data["X"], data["y"]
    
    encoder = get_network(
        spec.input.encoder_descriptor,
        in_dim=spec.input.total_num_features,
        num_class=50,
        device=DEVICE,
    )
    encoder.load_state_dict(torch.load(args.model_path, map_location=DEVICE))
    encoder.eval()

    classifier = get_network(
        spec.classifier.descriptor,
        in_dim=50,
        num_class=2,
        weight_path=spec.classifier.weight_path,
        device=DEVICE,
    )
    classifier.eval()

    formula = parse_formula(spec.general_info.formula)
    continuous_features = spec.input.continuous_features
    categorical_features = spec.input.categorical_features

    # --- 5. Evaluation ---
    print(f"\nRunning Strong PGD Attack with Categorical Expansion...")
    print(f"Restarts: {args.restarts}, Steps: {args.steps}, Step Size: {args.step_size}")
    
    total_samples = len(X)
    clean_correct = 0
    adv_correct = 0

    for i in range(0, total_samples, args.batch_size):
        batch_X = torch.tensor(X[i:i+args.batch_size], dtype=torch.float32, device=DEVICE)
        batch_y = torch.tensor(y[i:i+args.batch_size], dtype=torch.long, device=DEVICE)

        with torch.no_grad():
            clean_preds = classifier(encoder(batch_X)).argmax(dim=1)
            clean_correct += (clean_preds == batch_y).sum().item()

        # Run the improved attack
        x_adv = strong_pgd_attack(
            encoder, classifier, batch_X, batch_y, 
            formula, continuous_features, categorical_features,
            num_restarts=args.restarts,
            num_steps=args.steps,
            step_size=args.step_size
        )

        with torch.no_grad():
            adv_preds = classifier(encoder(x_adv)).argmax(dim=1)
            adv_correct += (adv_preds == batch_y).sum().item()

    # --- 6. Results ---
    acc_clean = clean_correct / total_samples
    acc_adv = adv_correct / total_samples

    print("\n" + "="*30)
    print(f"Clean Accuracy:       {acc_clean:.2%}")
    print(f"Adversarial Accuracy: {acc_adv:.2%}")
    print("-" * 30)

    base_clean = spec.general_info.base_accuracy_clean
    base_adv = spec.general_info.base_accuracy_adv
    target_clean = spec.general_info.target_accuracy_clean
    target_adv = spec.general_info.target_accuracy_adv

    clean_meets = acc_clean >= target_clean
    adv_meets = acc_adv >= target_adv
    
    print(f"Target Clean: {target_clean:.2%} | Target Adv: {target_adv:.2%}")
    
    if clean_meets and adv_meets:
        print("OVERALL: FULL POINTS")
    elif acc_clean >= base_clean and acc_adv >= base_adv:
        print("OVERALL: HALF POINTS")
    else:
        print("OVERALL: NO POINTS")

if __name__ == "__main__":
    main()