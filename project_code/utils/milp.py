"""
MILP encoding utilities for neural network verification.
"""

import torch
import torch.nn as nn
import numpy as np
import gurobipy as gp
from gurobipy import GRB
from typing import List, Tuple, Optional

from .bounds import propagate_bounds


class MILPEncoder:
    """Base class for MILP-based neural network encoding and bound computation."""

    def __init__(
        self,
        encoder: nn.Module,
        categorical_features: List[List[int]],
        tolerance: float = 1e-2,
    ):
        self.encoder = encoder
        self.categorical_features = categorical_features
        self.tolerance = tolerance
        self.in_dim = self._get_input_dim()

    def _get_input_dim(self) -> int:
        """Extract input dimension from the first linear layer."""
        for layer in self.encoder:
            if isinstance(layer, nn.Linear):
                return layer.in_features
        raise ValueError("Encoder must contain at least one Linear layer")

    def _configure_solver(self, model: gp.Model):
        """Configure Gurobi solver parameters."""
        model.Params.Threads = 0
        model.Params.MIPFocus = 1
        model.Params.Presolve = 2
        model.Params.Cuts = 2
        model.Params.MIPGap = 1e-4

    def _build_model(self, model: gp.Model, L_in: np.ndarray, U_in: np.ndarray, preact_bounds) -> list:
        """Build MILP model and return latent output variables."""
        x_vars = model.addMVar(shape=self.in_dim, lb=L_in, ub=U_in, name="x")

        # One-hot constraints for categorical features
        for group_idx, cat_group in enumerate(self.categorical_features):
            group_vars = [x_vars[i] for i in cat_group]
            model.addConstr(gp.quicksum(group_vars) == 1, name=f"onehot_{group_idx}")
            for i in cat_group:
                x_vars[i].vtype = GRB.BINARY

        # Encode network layers
        self.encoder.eval()
        curr_vars = x_vars.tolist()
        relu_layer_idx = 0

        for i, layer in enumerate(self.encoder):
            if isinstance(layer, nn.Linear):
                curr_vars = add_linear_layer(model, layer, curr_vars, i)
            elif isinstance(layer, nn.ReLU):
                curr_vars = add_relu_layer(model, curr_vars, preact_bounds[relu_layer_idx], i)
                relu_layer_idx += 1
            elif isinstance(layer, nn.ReLU6):
                curr_vars = add_relu_layer(model, curr_vars, preact_bounds[relu_layer_idx], i, cap=6.0)
                relu_layer_idx += 1
            elif isinstance(layer, nn.Flatten):
                pass
            else:
                raise NotImplementedError(f"Layer type {type(layer)} not supported")

        assert len(curr_vars) == 50, "Encoder output must be 50-dimensional"
        model.update()
        return curr_vars

    def _optimize_single_box(
        self,
        min_b: torch.Tensor,
        max_b: torch.Tensor,
        output_lb: np.ndarray,
        output_ub: np.ndarray,
        target_lb: Optional[np.ndarray] = None,
        target_ub: Optional[np.ndarray] = None,
        lb_verified: Optional[np.ndarray] = None,
        ub_verified: Optional[np.ndarray] = None,
        is_last_box: bool = False,
    ) -> bool:
        """
        Core MILP optimization for a single input box.

        Updates output_lb/output_ub in place.
        If target bounds and verified arrays are provided, uses early stopping.

        Args:
            is_last_box: If True and verification fails for any dimension, returns False immediately.

        Returns:
            True if optimization completes successfully, False if verification failed on last box.
        """
        preact_bounds, _, _ = propagate_bounds(self.encoder, min_b, max_b)
        L_in = min_b.cpu().numpy()
        U_in = max_b.cpu().numpy()

        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
            with gp.Model("milp_bounds", env=env) as model:
                self._configure_solver(model)
                latent_vars = self._build_model(model, L_in, U_in, preact_bounds)

                for j in range(50):
                    skip_lb = lb_verified is not None and lb_verified[j]
                    skip_ub = ub_verified is not None and ub_verified[j]

                    # Minimize for lower bound
                    if not skip_lb:
                        model.setObjective(latent_vars[j], GRB.MINIMIZE)
                        if target_lb is not None:
                            model.Params.BestObjStop = target_lb[j] + self.tolerance
                        model.optimize()
                        if model.Status in (GRB.OPTIMAL, GRB.USER_OBJ_LIMIT, GRB.TIME_LIMIT) and model.SolCount > 0:
                            output_lb[j] = min(output_lb[j], latent_vars[j].X)
                            if lb_verified is not None and target_lb is not None:
                                if latent_vars[j].X <= target_lb[j] + self.tolerance:
                                    lb_verified[j] = True

                        # Early exit on last box if dimension not verified
                        if is_last_box and lb_verified is not None and not lb_verified[j]:
                            return False

                    # Maximize for upper bound
                    if not skip_ub:
                        model.setObjective(latent_vars[j], GRB.MAXIMIZE)
                        if target_ub is not None:
                            model.Params.BestObjStop = target_ub[j] - self.tolerance
                        model.optimize()
                        if model.Status in (GRB.OPTIMAL, GRB.USER_OBJ_LIMIT, GRB.TIME_LIMIT) and model.SolCount > 0:
                            output_ub[j] = max(output_ub[j], latent_vars[j].X)
                            if ub_verified is not None and target_ub is not None:
                                if latent_vars[j].X >= target_ub[j] - self.tolerance:
                                    ub_verified[j] = True

                        # Early exit on last box if dimension not verified
                        if is_last_box and ub_verified is not None and not ub_verified[j]:
                            return False

        return True

    def compute_output_bounds(
        self, list_of_boxes: List[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute tight output bounds using MILP for all input boxes."""
        output_lb = np.full(50, np.inf)
        output_ub = np.full(50, -np.inf)

        for min_b, max_b in list_of_boxes:
            self._optimize_single_box(min_b, max_b, output_lb, output_ub)

        return output_lb, output_ub


class MILPVerifier(MILPEncoder):
    """MILP-based verifier that checks if output bounds satisfy target constraints."""

    def __init__(
        self,
        encoder: nn.Module,
        categorical_features: List[List[int]],
        target_lb: np.ndarray,
        target_ub: np.ndarray,
        tolerance: float = 1e-2,
    ):
        super().__init__(encoder, categorical_features, tolerance)
        self.target_lb = target_lb
        self.target_ub = target_ub

    def verify(self, list_of_boxes: List[Tuple[torch.Tensor, torch.Tensor]]) -> bool:
        """Verify if target bounds contain the reachable output set for all input boxes."""
        num_boxes = len(list_of_boxes)
        lb_verified = np.zeros(50, dtype=bool)
        ub_verified = np.zeros(50, dtype=bool)
        output_lb = np.full(50, np.inf)
        output_ub = np.full(50, -np.inf)

        for box_idx, (min_b, max_b) in enumerate(list_of_boxes):
            is_last_box = (box_idx == num_boxes - 1)

            success = self._optimize_single_box(
                min_b, max_b, output_lb, output_ub,
                target_lb=self.target_lb, target_ub=self.target_ub,
                lb_verified=lb_verified, ub_verified=ub_verified,
                is_last_box=is_last_box,
            )

            # Early exit if last box verification failed
            if not success:
                return False

            # Early exit if all dimensions verified
            if np.all(lb_verified) and np.all(ub_verified):
                return True

        return False


def add_linear_layer(model: gp.Model, layer: nn.Linear, in_vars, layer_idx: int, bounds_for_layer=None):
    """
    Add a linear layer to the MILP model with explicit bound setting.
    
    Args:
        model: Gurobi model
        layer: PyTorch Linear layer
        in_vars: List of input Gurobi variables
        layer_idx: Index of the layer
        bounds_for_layer: List of (L, U) tuples for the OUTPUT of this linear layer
                          (i.e., the pre-activations of the next layer).
    """
    W = layer.weight.detach().cpu().numpy()
    b = layer.bias.detach().cpu().numpy()
    out_dim, in_dim = W.shape
    assert len(in_vars) == in_dim

    out_vars = []
    for j in range(out_dim):
        # OPTIMIZATION: Set explicit LB and UB if bounds are available.
        # This helps Gurobi's presolve and branch-and-bound algorithms.
        lb_val = -GRB.INFINITY
        ub_val = GRB.INFINITY
        
        if bounds_for_layer is not None:
            lb_val, ub_val = bounds_for_layer[j]
        
        # Create variable with tight bounds
        a_j = model.addVar(lb=lb_val, ub=ub_val, name=f"a_{layer_idx}_{j}")
        
        expr = gp.LinExpr(b[j])
        for i in range(in_dim):
            expr.addTerms(W[j, i], in_vars[i])
        model.addLConstr(a_j == expr, name=f"lin_{layer_idx}_{j}")
        out_vars.append(a_j)

    return out_vars


def add_relu_layer(model: gp.Model, pre_vars, bounds_for_layer, layer_idx: int, cap: float = None):
    """
    Add a ReLU layer to the MILP model using Big-M encoding with optimized bounds.
    
    Args:
        model: Gurobi model
        pre_vars: List of pre-activation Gurobi variables (from the previous linear layer)
        bounds_for_layer: List of (L_j, U_j) tuples for the pre-activations
        layer_idx: Index of the layer (for naming)
        cap: Optional upper bound for activation (e.g., 6.0 for ReLU6)

    Returns:
        List of output Gurobi variables (post-ReLU activations)
    """
    assert len(pre_vars) == len(bounds_for_layer)

    out_vars = []
    for j, a_j in enumerate(pre_vars):
        L_j, U_j = bounds_for_layer[j]

        # Calculate the tightest possible upper bound for the output variable.
        # This explicit bound setting is crucial for solver efficiency.
        current_ub = U_j
        if cap is not None:
            current_ub = min(max(0.0, U_j), cap)
        # Ensure UB is at least 0 (handling cases where U_j is negative)
        current_ub = max(0.0, current_ub)

        # ---------------------------------------------------------
        # CASE 1: Always Inactive (Dead Neuron)
        # ---------------------------------------------------------
        # If the upper bound of the input is <= 0, the ReLU output is always 0.
        # We set tight bounds (0,0) so the solver treats this as a constant.
        if U_j <= 0:
            h_j = model.addVar(lb=0.0, ub=0.0, name=f"h_{layer_idx}_{j}")
        
        # ---------------------------------------------------------
        # CASE 2: Always Active (Linear Neuron)
        # ---------------------------------------------------------
        # If the lower bound is >= 0, ReLU behaves like the identity function y = x.
        # We avoid creating a binary variable here.
        elif L_j >= 0:
            # Note: We set lb=L_j because we know input is positive.
            h_j = model.addVar(lb=L_j, ub=current_ub, name=f"h_{layer_idx}_{j}")
            model.addLConstr(h_j == a_j, name=f"relu_pass_{layer_idx}_{j}")
            
            # If using ReLU6 (cap), strictly enforce the cap
            if cap is not None:
                model.addLConstr(h_j <= cap, name=f"relu_cap_{layer_idx}_{j}")

        # ---------------------------------------------------------
        # CASE 3: Unstable (Crossing Zero)
        # ---------------------------------------------------------
        # L_j < 0 < U_j. The neuron can be ON or OFF.
        # We must use the Big-M formulation with a binary variable.
        else:
            h_j = model.addVar(lb=0.0, ub=current_ub, name=f"h_{layer_idx}_{j}")
            s_j = model.addVar(vtype=GRB.BINARY, name=f"s_{layer_idx}_{j}") # 'a' in slides

            # Constraint 1: y >= x
            model.addLConstr(h_j >= a_j, name=f"relu_ge_x_{layer_idx}_{j}")

            # Constraint 2: y <= x - L(1 - a)
            # When a=1 (active), this becomes y <= x (combined with y>=x, implies y=x)
            # When a=0 (inactive), this becomes y <= x - L (relaxed upper bound)
            model.addLConstr(
                h_j <= a_j - L_j * (1 - s_j),
                name=f"relu_le_x_minus_L_{layer_idx}_{j}"
            )

            # Constraint 3: y <= U * a
            # When a=0 (inactive), this forces y <= 0. Combined with lb=0, implies y=0.
            # When a=1 (active), this forces y <= U.
            model.addLConstr(h_j <= current_ub * s_j, name=f"relu_le_U_times_a_{layer_idx}_{j}")

        out_vars.append(h_j)

    return out_vars
