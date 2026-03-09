import time
from typing import List, Tuple, Optional, TypeAlias

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .formula_parsing import Formula
from .bounds import get_boxes_from_formula

# Type aliases for improved signature readability
FeatureGroups: TypeAlias = List[List[int]]
Bounds: TypeAlias = Tuple[torch.Tensor, torch.Tensor]

class ConstraintsUtils:
    """
    Static utilities for enforcing geometric and categorical constraints on tensors.
    """
    
    @staticmethod
    def project_box(x: torch.Tensor, min_b: torch.Tensor, max_b: torch.Tensor) -> torch.Tensor:
        """
        Projects the input tensor `x` onto the hyperrectangle defined by [min_b, max_b].
        
        Rationale:
            Adversarial perturbations must remain within the valid input domain. We use clamping to force any out-of-bounds
            values back to the nearest boundary.
        """
        return torch.clamp(x, min=min_b, max=max_b)

    @staticmethod
    def enforce_one_hot(x: torch.Tensor, groups: FeatureGroups) -> torch.Tensor:
        """
        Enforces strict one-hot encoding for categorical features.
        
        Mechanism:
            For each feature group, it finds the index with the maximum value (argmax)
            and sets it to 1.0, while setting all others in that group to 0.0.
        """
        if not groups:
            return x
        
        res = x.clone()
        for group in groups:
            # Select the indices belonging to the current categorical group
            g_idx = torch.tensor(group, device=x.device, dtype=torch.long)
            
            # Identify the "winner" category for each sample in the batch
            max_idx = torch.argmax(res[:, g_idx], dim=1)
            
            # Zero out the entire group first
            res[:, g_idx] = 0.0
            
            # Set the winning category index to 1.0
            # We use advanced indexing: [batch_indices, winning_column_indices]
            res[torch.arange(x.shape[0], device=x.device), g_idx[max_idx]] = 1.0
            
        return res

class HybridPGDAttacker:
    """
    Generates adversarial examples using a Hybrid Projected Gradient Descent (PGD) approach.
    
    Strategy:
        1. Continuous Features: Optimized via standard PGD (iterative gradient updates).
        2. Categorical Features: Optimized via combinatorial sampling (randomized search).
        
    This separation is necessary because standard gradients do not work well for discrete/categorical 
    constraints (gradients are zero almost everywhere or meaningless for discrete switches).
    """
    def __init__(
        self, 
        encoder: nn.Module, 
        classifier: nn.Module, 
        continuous_features: List[int],
        categorical_features: FeatureGroups,
        steps: int = 7,
        step_size_factor: float = 0.2,
        categorical_samples: int = 20
    ):
        self.encoder = encoder
        self.classifier = classifier
        self.cont_feats = continuous_features
        self.cat_feats = categorical_features
        self.steps = steps
        
        # Step size is defined as a fraction of the box size (max - min).
        # This ensures the attack scales correctly whether features are in range [0,1] or [0, 1000].
        self.step_size_factor = step_size_factor
        self.cat_samples = categorical_samples

    def attack(self, x: torch.Tensor, y: torch.Tensor, formula: Formula) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Main entry point. Finds the worst-case perturbation for input `x` that satisfies `formula`.
        """
        # A single logical formula (e.g., "(A > 5) OR (B < 3)") can result in multiple disjoint 
        # geometric regions ("boxes"). We must search ALL valid boxes to find the worst attack.
        boxes = get_boxes_from_formula(formula, x, self.cont_feats)
        if not boxes: 
            return x.detach(), y

        batch_size = x.shape[0]
        
        # We maintain the "best" (strongest) adversarial example found so far across all boxes.
        best_x = x.clone()
        # Initialize max_losses with -inf so any valid attack will override it.
        max_losses = torch.full((batch_size,), -float('inf'), device=x.device)

        # Pre-compute mask to ensure gradients only update continuous features.
        cont_mask = torch.zeros(x.shape[1], device=x.device)
        cont_mask[self.cont_feats] = 1.0

        for min_b, max_b in boxes:
            # Some boxes might be invalid for specific samples (where min > max).
            # We filter for validity to avoid numerical errors.
            valid_mask = (min_b <= max_b).all(dim=1)
            if not valid_mask.any(): 
                continue

            # Extract only the valid subset of data to optimize
            x_sub = x[valid_mask]
            
            # Run the optimization (PGD + Sampling)
            adv_sub, loss_sub = self._optimize_subset(
                x_sub, y[valid_mask], 
                min_b[valid_mask], max_b[valid_mask], 
                cont_mask
            )

            # Check if this specific box produced a stronger attack (higher loss) than previous boxes
            global_indices = torch.where(valid_mask)[0]
            improved = loss_sub > max_losses[global_indices]
            
            # Update the global best result where improvement occurred
            if improved.any():
                idx = global_indices[improved]
                best_x[idx] = adv_sub[improved]
                max_losses[idx] = loss_sub[improved]

        return best_x.detach(), y

    def _optimize_subset(self, x, y, min_b, max_b, cont_mask):
        """
        Runs the core optimization loop on a valid subset of data.
        Phase 1: Gradient Descent on continuous features.
        Phase 2: Random sampling on categorical features.
        """
        
        # --- Phase 1: PGD for Continuous Features ---
        
        # Handle Infinite Bounds:
        # PGD needs a step size. If bounds are -inf/inf, the box size is infinite.
        # We substitute infinite bounds with a local region [x-1, x+1] to define a 
        # reasonable step size.
        safe_min = torch.where(torch.isinf(min_b), x - 1.0, min_b)
        safe_max = torch.where(torch.isinf(max_b), x + 1.0, max_b)
        
        step_size = (safe_max - safe_min) * self.step_size_factor
        
        # Random Initialization:
        # Start from a random point within the box to avoid getting stuck in local minima
        # near the original input. This is standard practice in PGD (Madry et al.).
        noise = torch.rand_like(x) * (safe_max - safe_min) + safe_min
        x_pgd = torch.where(cont_mask.bool(), noise, x)
        
        # Ensure initialization is valid
        x_pgd = ConstraintsUtils.project_box(x_pgd, min_b, max_b)

        for _ in range(self.steps):
            x_pgd.requires_grad_(True)
            if x_pgd.grad is not None: 
                x_pgd.grad.zero_()
            
            # Forward pass through the entire model
            loss = F.cross_entropy(self.classifier(self.encoder(x_pgd)), y)
            
            # Calculate gradients w.r.t input
            grad = torch.autograd.grad(loss, x_pgd)[0]

            with torch.no_grad():
                # PGD Step: Move in the direction of the gradient sign (L_inf norm logic).
                # We mask with `cont_mask` to strictly prevent categorical features from drifting.
                x_pgd += step_size * grad.sign() * cont_mask
                
                # Projection Step: Clip back to valid box constraints
                x_pgd = ConstraintsUtils.project_box(x_pgd, min_b, max_b)

        # --- Phase 2: Categorical Sampling ---
        # Now that continuous features are optimized, we try different categorical combinations
        # to see if we can push the loss even higher.
        with torch.no_grad(): 
            return self._sample_categorical(x_pgd, y, min_b, max_b)

    def _sample_categorical(self, x: torch.Tensor, y: torch.Tensor, min_b: torch.Tensor, max_b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Efficiently evaluates multiple categorical variants via batch expansion.
        """
        batch_size = x.shape[0]
        
        # 1. Generate Variants
        # Instead of looping, we create a tensor of shape (Batch, K, Features)
        # K = number of random variants per sample + 1 (original)
        vars_tensor = torch.stack([
            self._generate_variants(x[i], min_b[i], max_b[i]) 
            for i in range(batch_size)
        ], dim=0)
        
        K = vars_tensor.shape[1]
        
        # 2. Flatten for Inference
        # Neural networks expect (N, Features). We flatten (Batch, K) -> (Batch * K).
        flat_vars = vars_tensor.view(-1, x.shape[1])
        flat_logits = self.classifier(self.encoder(flat_vars))
        
        # 3. Compute Losses
        # We must repeat the target labels `y` to match the expanded batch size.
        # y: [A, B] -> y_expanded: [A, A... (K times), B, B... (K times)]
        y_expanded = y.unsqueeze(1).repeat(1, K).view(-1)
        flat_losses = F.cross_entropy(flat_logits, y_expanded, reduction='none')
        
        # 4. Selection
        # Reshape losses back to (Batch, K) to find the max loss for each original sample.
        losses = flat_losses.view(batch_size, K)
        best_losses, best_indices = torch.max(losses, dim=1)
        
        # Extract the specific variant that caused the max loss using integer array indexing.
        best_x = vars_tensor[torch.arange(batch_size), best_indices]
        
        return best_x, best_losses

    def _generate_variants(self, x: torch.Tensor, min_b: torch.Tensor, max_b: torch.Tensor) -> torch.Tensor:
        """
        Generates `cat_samples` random variants for a single input `x`.
        Uses a vectorized 'scatter-add' trick to avoid Python loops for bit flipping.
        """
        total_variants = self.cat_samples + 1
        
        # Create copies of the input to mutate
        variants = x.repeat(total_variants, 1)
        
        # A categorical group is "mutable" only if the constraints allow full range [0, 1].
        # If min_b[i]=1, that category is fixed active. If max_b[i]=0, it's fixed inactive.
        is_mutable = lambda g: all(min_b[i] == 0.0 and max_b[i] == 1.0 for i in g)
        mutable_groups = [g for g in self.cat_feats if is_mutable(g)]

        if mutable_groups:
            # We mutate variants indices 1 to K. Index 0 remains the "clean" optimized input.
            for group in mutable_groups:
                # Randomly select which category should be active for each variant
                rand_indices = torch.randint(0, len(group), (self.cat_samples,), device=x.device)
                
                # Convert group-relative indices (0..len(group)) to global feature indices
                global_indices = torch.tensor(group, device=x.device)[rand_indices]
                
                # The "Argmax Trick":
                # We want to force specific indices to be 1.0 after one-hot encoding.
                # Instead of manually setting 1s and 0s, we add a massive value (+1e9) 
                # to the target indices. The subsequent argmax in `enforce_one_hot` 
                # will guarantee these indices are selected.
                variants[1:, :].scatter_add_(
                    1, 
                    global_indices.unsqueeze(1), 
                    torch.full((self.cat_samples, 1), 1e9, device=x.device)
                )

            # Apply the one-hot constraint to finalize the discrete states
            variants = ConstraintsUtils.enforce_one_hot(variants, self.cat_feats)
            
        return variants

def train_adversarial(
    encoder: nn.Module,
    classifier: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    formula: Formula,
    continuous_features: List[int],
    categorical_features: FeatureGroups,
    device: str = "cpu",
    num_epochs: int = 35,
    batch_size: int = 64,
    lr: float = 5e-3,
    adv_weight: float = 0.5,
    pgd_steps: int = 7,
    warmup_epochs: int = 5,
    categorical_samples: int = 20,
    time_limit: float = 120,
) -> nn.Module:
    """
    Performs adversarial training on the Encoder.
    
    The Classifier is kept frozen. The goal is to train the Encoder to produce latent 
    representations that are robust to perturbations in the input space defined by `formula`.
    """
    
    # Freeze Classifier: We assume a pre-trained classifier and only want to robustify the representation.
    classifier.eval()
    for p in classifier.parameters(): 
        p.requires_grad = False
        
    encoder.train()
    optimizer = torch.optim.Adam(encoder.parameters(), lr=lr)
    
    # Initialize the attacker utility
    attacker = HybridPGDAttacker(
        encoder, classifier,
        continuous_features, categorical_features,
        steps=pgd_steps,
        categorical_samples=categorical_samples
    )
    
    # Standard PyTorch data loading for shuffling and batching
    dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_train, dtype=torch.float32), 
        torch.tensor(y_train, dtype=torch.long)
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    start_time = time.time()
    # Apply a safety buffer (0.9x) to the time limit to ensure we save/return before hard timeout
    time_limit = time_limit * 0.9
    
    print(f"Starting Robust Training: {num_epochs} Epochs")

    for epoch in range(num_epochs):
        total_loss = 0.0
        batch_count = 0
        
        for bx, by in loader:
            # Check time limit at every batch to allow granular stopping
            if (time.time() - start_time) >= time_limit:
                print(f"Time limit reached at epoch {epoch}. Stopping.")
                return encoder

            bx, by = bx.to(device), by.to(device)

            # 1. Compute Standard (Clean) Loss
            # This ensures the model maintains accuracy on normal data.
            clean_logits = classifier(encoder(bx))
            clean_loss = F.cross_entropy(clean_logits, by)
            
            loss = clean_loss

            # 2. Compute Adversarial Loss (Post-Warmup)
            # We delay adversarial training by `warmup_epochs` to let the encoder learn 
            # basic features first. Attacking a randomly initialized model often prevents convergence.
            if epoch >= warmup_epochs:
                # Generate adversarial examples
                ax, ay = attacker.attack(bx, by, formula)
                
                # Compute loss on adversarial examples
                adv_logits = classifier(encoder(ax))
                adv_loss = F.cross_entropy(adv_logits, ay)
                
                # Total loss is a weighted sum of clean and adversarial performance
                loss = (1 - adv_weight) * clean_loss + adv_weight * adv_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            batch_count += 1

        print(f"Epoch {epoch+1} | Avg Loss: {total_loss/batch_count:.4f}")

    return encoder