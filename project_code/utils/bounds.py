import sys
import torch
import numpy as np
import torch.nn as nn

from typing import List, Tuple, Optional
from .formula_parsing import Formula, And, Or, Cmp, Var, Float, Abs, Sub, Neg


def get_boxes_from_formula(
    formula: Formula, x_orig: torch.Tensor, continuous_features: List[int]
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Calculates a list of axis-aligned bounding boxes that form a union representing the valid region.

    This function traverses the formula's AST and converts it into a Disjunctive Normal Form (DNF)-like
    list of conjunctive clauses, where each clause is represented as a bounding box.

    Args:
        formula: The parsed formula AST.
        x_orig: The original, unperturbed input tensor. Can be 1D or 2D (batched).
        continuous_features: A list of indices for continuous features.

    Returns:
        A list of (min_bounds, max_bounds) tuples. Each tuple represents a single
        axis-aligned box in the union of valid regions.
    """
    if x_orig.dim() == 1:
        x_orig = x_orig.unsqueeze(0)
        squeezed_output = True
    else:
        squeezed_output = False

    num_features = x_orig.shape[1]
    continuous_set = set(continuous_features)

    def get_var_indices(node: Var) -> List[int]:
        slice_str = node.name[2:-1]
        if ':' in slice_str:
            parts = slice_str.split(':')
            start = int(parts[0]) if parts[0] else 0
            end = int(parts[1]) if parts[1] else num_features
            return list(range(start, end))
        else:
            return [int(slice_str)]

    def intersect_boxes(box1: Tuple[torch.Tensor, torch.Tensor], box2: Tuple[torch.Tensor, torch.Tensor]) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Intersects two bounding boxes. Returns None if intersection is empty."""
        min_b1, max_b1 = box1
        min_b2, max_b2 = box2
        intersect_min = torch.max(min_b1, min_b2)
        intersect_max = torch.min(max_b1, max_b2)
        
        # Only discard if no sample is valid
        is_sample_valid = (intersect_min <= intersect_max).all(dim=1)   # (batch_size)
        
        if not is_sample_valid.any():
            return None 
        
        return intersect_min, intersect_max
    
    def traverse(node: Formula) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Recursively traverses the AST, returning a list of bounding boxes."""
        if isinstance(node, Or):
            left_boxes = traverse(node.left)
            right_boxes = traverse(node.right)
            res = left_boxes + right_boxes
            return res

        if isinstance(node, And):
            left_boxes = traverse(node.left)
            right_boxes = traverse(node.right)
            
            intersected_list = []
            for l_box in left_boxes:
                for r_box in right_boxes:
                    intersected_box = intersect_boxes(l_box, r_box)
                    if intersected_box is not None:
                        intersected_list.append(intersected_box)
            
            return intersected_list

        min_b = torch.full_like(x_orig, float('-inf'))
        max_b = torch.full_like(x_orig, float('inf'))

        if not isinstance(node, Cmp):
            print(f"WARNING: Unhandled formula node type in get_boxes_from_formula: {type(node).__name__} ('{node}')", file=sys.stderr)
        else:
            if isinstance(node.left, Abs) and isinstance(node.left.inner, Sub) and node.op in ['<=', '<']:
                sub_expr = node.left.inner
                if (isinstance(sub_expr.left, Var) and sub_expr.left.name.startswith('x[') and
                        isinstance(sub_expr.right, Var) and sub_expr.right.name.startswith('x_orig[') and
                        isinstance(node.right, Float)):

                    indices = get_var_indices(sub_expr.left)
                    eps = node.right.value
                    for i in indices:
                        if i in continuous_set:
                            min_b[:, i] = x_orig[:, i] - eps
                            max_b[:, i] = x_orig[:, i] + eps
                else:
                    print(f"WARNING: Unhandled Abs/Sub comparison structure in get_boxes_from_formula: {node}", file=sys.stderr)

            elif (node.op == '=' and isinstance(node.left, Var) and node.left.name.startswith('x[') and
                  isinstance(node.right, Var) and node.right.name.startswith('x_orig[')):
                indices = get_var_indices(node.left)
                for i in indices:
                    min_b[:, i] = x_orig[:, i]
                    max_b[:, i] = x_orig[:, i]

            elif isinstance(node.left, Var) and node.left.name.startswith('x[') and isinstance(node.right, (Float, Neg)):
                val = 0.0
                if isinstance(node.right, Float):
                    val = node.right.value
                elif isinstance(node.right, Neg) and isinstance(node.right.inner, Float):
                    val = -node.right.inner.value

                indices = get_var_indices(node.left)
                for i in indices:
                    if i in continuous_set:
                        if node.op in ['<=', '<']:
                            max_b[:, i] = val
                        elif node.op in ['>=', '>']:
                            min_b[:, i] = val
            else:
                print(f"WARNING: Unhandled formula comparison structure in get_boxes_from_formula: {node}", file=sys.stderr)
        
        res = [(min_b, max_b)]
        return res

    result_boxes = traverse(formula)
    final_boxes = []
    # Build mask for non-continuous (categorical) features
    cat_mask = torch.ones(num_features, dtype=torch.bool)
    cat_mask[list(continuous_set)] = False

    for min_b, max_b in result_boxes:
        # Set default bounds for categorical features: 0/1 instead of -inf/+inf
        min_b[:, cat_mask] = torch.where(torch.isinf(min_b[:, cat_mask]), torch.zeros_like(min_b[:, cat_mask]), min_b[:, cat_mask])
        max_b[:, cat_mask] = torch.where(torch.isinf(max_b[:, cat_mask]), torch.ones_like(max_b[:, cat_mask]), max_b[:, cat_mask])
        
        # Check validity per sample
        is_valid = (min_b <= max_b).all(dim=1)  # (batch_size)
        
        if is_valid.any():
            # For invalid samples, set bounds to (inf,-inf) so they are ignored/detectable
            min_b_clean = min_b.clone()
            max_b_clean = max_b.clone()
            
            if not is_valid.all():
                min_b_clean[~is_valid] = float('inf')
                max_b_clean[~is_valid] = float('-inf')
                
            final_boxes.append((min_b_clean, max_b_clean))

    if squeezed_output:
        final_boxes = [(b[0].squeeze(0), b[1].squeeze(0)) for b in final_boxes]

    return final_boxes


def get_input_bounds(
    formula: Formula, x_orig: np.ndarray, continuous_features: List[int]
) -> Tuple[np.ndarray, np.ndarray]:
    x_orig_tensor = torch.from_numpy(x_orig).float()
    
    list_of_boxes = get_boxes_from_formula(formula, x_orig_tensor, continuous_features)

    if not list_of_boxes:
        raise ValueError("Formula resulted in an empty valid region.")

    min_bounds_list = [box[0] for box in list_of_boxes]
    max_bounds_list = [box[1] for box in list_of_boxes]
    
    union_min_b = torch.min(torch.stack(min_bounds_list), dim=0).values
    union_max_b = torch.max(torch.stack(max_bounds_list), dim=0).values

    union_min_b[torch.isinf(union_min_b)] = x_orig_tensor[torch.isinf(union_min_b)]
    union_max_b[torch.isinf(union_max_b)] = x_orig_tensor[torch.isinf(union_max_b)]

    L_in = union_min_b.cpu().numpy()
    U_in = union_max_b.cpu().numpy()

    return L_in, U_in


def propagate_bounds(network: nn.Sequential, initial_L: torch.Tensor, initial_U: torch.Tensor):
    """
    Propagates L_infinity box bounds through a PyTorch model using Box (Interval Arithmetics).

    Args:
        network: A PyTorch nn.Sequential model containing Linear and ReLU layers.
        initial_L: Lower bound of the input specification (shape: [input_dim]).
        initial_U: Upper bound of the input specification (shape: [input_dim]).

    Returns:
        Tuple of:
        - pre_relu_bounds: A list where index `k` corresponds to the k-th ReLU layer.
                           Each element is a list of (L, U) tuples for the PRE-ACTIVATION
                           values (i.e., output of the preceding Linear layer).
        - output_L: Final output lower bounds (numpy array).
        - output_U: Final output upper bounds (numpy array).
    """
    pre_relu_bounds = []

    L = initial_L
    U = initial_U

    for layer in network:
        if isinstance(layer, nn.Linear):
            W = layer.weight
            b = layer.bias

            W_plus = torch.clamp(W, min=0)
            W_minus = torch.clamp(W, max=0)

            new_L = W_plus @ L + W_minus @ U + b
            new_U = W_plus @ U + W_minus @ L + b

            L = new_L
            U = new_U

        elif isinstance(layer, nn.ReLU):
            pre_relu_bounds.append(list(zip(L.tolist(), U.tolist())))
            L = torch.clamp(L, min=0)
            U = torch.clamp(U, min=0)

        elif isinstance(layer, nn.ReLU6):
            pre_relu_bounds.append(list(zip(L.tolist(), U.tolist())))
            L = torch.clamp(L, min=0, max=6)
            U = torch.clamp(U, min=0, max=6)

    output_L = L.detach().cpu().numpy()
    output_U = U.detach().cpu().numpy()

    return pre_relu_bounds, output_L, output_U