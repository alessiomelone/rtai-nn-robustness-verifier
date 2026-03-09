import torch
import torch.nn as nn

class Bound:
    def __init__(self, lb: torch.Tensor, ub: torch.Tensor) -> None:
        assert lb.shape == ub.shape
        assert (lb > ub).sum() == 0
        self.lb = lb
        self.ub = ub



class RelationalConstraint:
    def __init__(self, lc_weight: torch.Tensor, uc_weight: torch.Tensor, lc_bias: torch.Tensor, uc_bias: torch.Tensor) -> None:
        assert lc_weight.shape == uc_weight.shape
        assert lc_bias.shape == uc_bias.shape
        self.lc_weight = lc_weight
        self.uc_weight = uc_weight
        self.lc_bias = lc_bias
        self.uc_bias = uc_bias



class AbstractInputLayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: Bound) -> Bound:
        # do initial flatten here and when creating the abstract transformer, skip when flatten layer
        self.bound = Bound(x.lb.flatten(), x.ub.flatten())
        return self.bound
        
    def backsubstitution(self, constraint: RelationalConstraint) -> None:
        # save concretized bounds in the bias arguments of RelationalConstraint
        uc_pos = torch.where(constraint.uc_weight > 0, constraint.uc_weight, 0)
        uc_neg = torch.where(constraint.uc_weight < 0, constraint.uc_weight, 0)
        lc_pos = torch.where(constraint.lc_weight > 0, constraint.lc_weight, 0)
        lc_neg = torch.where(constraint.lc_weight < 0, constraint.lc_weight, 0)

        constraint.uc_bias = constraint.uc_bias \
            + (uc_pos * self.bound.ub).sum(dim=1) \
            + (uc_neg * self.bound.lb).sum(dim=1)

        constraint.lc_bias = constraint.lc_bias \
            + (lc_pos * self.bound.lb).sum(dim=1) \
            + (lc_neg * self.bound.ub).sum(dim=1)
        
        constraint.lc_weight = torch.zeros_like(constraint.lc_weight)
        constraint.uc_weight = torch.zeros_like(constraint.uc_weight)



class AbstractLinearLayer(nn.Module):
    def __init__(self, linear: nn.Linear, previous: nn.Module) -> None:
        super().__init__()
        self.weight = linear.weight.detach()  # shape [out, in]
        self.out_dim = self.weight.size(0)
        self.bias = torch.zeros(self.out_dim, requires_grad=False) if linear.bias is None else linear.bias.detach()
        self.previous = previous
        self.backsubst = isinstance(previous, (AbstractReluLayer, AbstractInputLayer))
    
    def forward(self, x: Bound) -> Bound:
        if self.backsubst and self.previous is not None:
            constraint = RelationalConstraint(self.weight, self.weight, self.bias, self.bias)
            self.previous.backsubstitution(constraint)
            return Bound(constraint.lc_bias, constraint.uc_bias)
        
        pos = torch.where(self.weight > 0, self.weight, 0)
        neg = torch.where(self.weight < 0, self.weight, 0)
        
        lb = pos @ x.lb + neg @ x.ub + self.bias
        ub = pos @ x.ub + neg @ x.lb + self.bias
        
        return Bound(lb, ub)
    
    def backsubstitution(self, constraint: RelationalConstraint) -> None:
        # update bias before weight so that there is no size mismatch
        constraint.lc_bias = constraint.lc_bias + constraint.lc_weight @ self.bias
        constraint.uc_bias = constraint.uc_bias + constraint.uc_weight @ self.bias
        constraint.lc_weight = constraint.lc_weight @ self.weight
        constraint.uc_weight = constraint.uc_weight @ self.weight
        self.previous.backsubstitution(constraint)



class AbstractReluLayer(nn.Module):
    def __init__(self, is_relu6: bool, previous: nn.Module) -> None:
        super().__init__()
        self.is_relu6 = is_relu6
        self.previous = previous
        # since previous is guaranteed to be a linear layer, we can just get the dimension from there
        self.alpha = torch.nn.Parameter(torch.rand(previous.out_dim), True)
        # self.alpha = torch.nn.Parameter(torch.randn(previous.out_dim), True)

        if is_relu6:
            self.beta = torch.nn.Parameter(torch.rand(previous.out_dim), True)
            # self.beta = torch.nn.Parameter(torch.randn(previous.out_dim), True)

    def forward(self, x: Bound) -> Bound:
        l_in, u_in = x.lb, x.ub
        lb, ub = l_in.clone(), u_in.clone()
        alpha = torch.sigmoid(self.alpha)

        if not self.is_relu6:   # Regular ReLU
            lb, ub, lb_slope, ub_slope, lb_bias, ub_bias = self._regular_relu_bounds(
                l_in, u_in, lb, ub, alpha
            )
        else:   # ReLU 6
            beta = torch.sigmoid(self.beta)
            lb, ub, lb_slope, ub_slope, lb_bias, ub_bias = self._relu6_bounds(
                l_in, u_in, lb, ub, alpha, beta
            )

        self.lb_weight = torch.diag(lb_slope)
        self.ub_weight = torch.diag(ub_slope)
        self.lb_bias = lb_bias
        self.ub_bias = ub_bias

        return Bound(lb, ub)

    def _regular_relu_bounds(
        self,
        l_in: torch.Tensor,
        u_in: torch.Tensor,
        lb: torch.Tensor,
        ub: torch.Tensor,
        alpha: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        neg_0 = (u_in <= 0)
        pos_0 = (l_in >= 0)
        crossing_0 = ~(neg_0 | pos_0)
        slope = u_in / (u_in - l_in)     # lambda coefficient

        # strictly negative: y = 0
        lb[neg_0] = 0.0
        ub[neg_0] = 0.0

        # strictly positive: y = x, so no need to change anything

        # crossing: use alpha * x lower, upper remains the same
        lb[crossing_0] = alpha[crossing_0] * l_in[crossing_0]
        # upper bound stays the same because the expression below is u_in[crossing_0]
        # ub[crossing_0] = lambda * (u_in[crossing_0] - l_in[crossing_0])

        # =================================
        # ==== Params backsubstitution ====
        # =================================
        # lower slope: 0 (neg_0), 1 (pos_0), alpha (crossing)
        lb_slope = torch.zeros_like(l_in)
        lb_slope[pos_0] = 1.0
        lb_slope[crossing_0] = alpha[crossing_0]

        # upper slope: 0 (neg_0), 1 (pos_0), slope (crossing)
        ub_slope = torch.zeros_like(l_in)
        ub_slope[pos_0] = 1.0
        ub_slope[crossing_0] = slope[crossing_0]

        # lower bias: always 0
        lb_bias = torch.zeros_like(l_in)
        # upper bias: 0 (neg_0 and pos_0), -slope * l (crossing)
        ub_bias = torch.zeros_like(l_in)
        ub_bias[crossing_0] = -slope[crossing_0] * l_in[crossing_0]

        return lb, ub, lb_slope, ub_slope, lb_bias, ub_bias

    def _relu6_bounds(
        self,
        l_in: torch.Tensor,
        u_in: torch.Tensor,
        lb: torch.Tensor,
        ub: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        neg_0 = (u_in <= 0)
        pos_0 = (l_in >= 0)
        crossing_0 = ~(neg_0 | pos_0)
        slope = u_in / (u_in - l_in)

        le_6 = (u_in <= 6.0)
        ge_6 = (l_in >= 6.0)

        # Cases:
        case_A = neg_0                     # (u <= 0)
        case_B = pos_0 & le_6              # (0 <= l < u <= 6)
        case_C = crossing_0 & le_6         # (l < 0 < u <= 6)
        case_D = pos_0 & ~le_6 & ~ge_6     # (0 <= l < 6 < u)
        case_E = crossing_0 & ~le_6        # (l < 0 < 6 < u)
        case_F = ge_6                      # (l >= 6)

        # ---- Case A (u <= 0) ----
        #   y = 0
        lb[case_A] = 0.0
        ub[case_A] = 0.0

        # ---- Case B (0 <= l < u <= 6) ----
        #   ReLU6 is y = x in this region, so no need to change anything

        # ---- Case C (l < 0 < u <= 6) ----
        #   reuse regular ReLU calculations, upper bound stays the same
        lb[case_C] = alpha[case_C] * l_in[case_C]
        # upper bound stays the same because the expression below is u_in[case_C]
        # ub[case_C] = lambda * (u_in[case_C] - l_in[case_C])

        # ---- Case D (0 <= l < 6 < u) ----
        #   lower: secant from (l, l) to (u, 6)
        #   upper: y <= beta * (x - 6) + 6, beta in [0,1]
        # lower bound stays the same because the expression below is l_in[case_D]
        # lb[case_D] = gamma * (l_in[case_D] - l_in[case_D]) + l_in[case_D]
        ub[case_D] = beta[case_D] * (u_in[case_D] - 6.0) + 6.0

        # ---- Case E (l < 0 < 6 < u) ----
        #   lower: secant from (0,0) to (u,6)
        #   upper: secant from (l,0) to (6,6)
        m_low = 6.0 / u_in
        m_up = 6.0 / (6.0 - l_in)
        lb[case_E] = m_low[case_E] * l_in[case_E]
        ub[case_E] = m_up[case_E] * (u_in[case_E] - l_in[case_E])
        
        # ---- Case F (l >= 6) ----
        #   y = 6
        lb[case_F] = 6.0
        ub[case_F] = 6.0

        # =================================
        # ==== Params backsubstitution ====
        # =================================
        lb_slope = torch.zeros_like(l_in)
        ub_slope = torch.zeros_like(l_in)
        lb_bias = torch.zeros_like(l_in)
        ub_bias = torch.zeros_like(l_in)

        # ---- Case A (u <= 0) ----
        #   y = 0
        # slopes 0, biases 0 (default)

        # ---- Case B (0 <= l < u <= 6) ----
        #   y = x
        lb_slope[case_B] = 1.0
        ub_slope[case_B] = 1.0
        # lb_bias, ub_bias stay 0

        # ---- Case C (l < 0 < u <= 6) ----
        #   lower: y >= alpha * x
        #   upper: secant from (l,0) to (u,u)
        lb_slope[case_C] = alpha[case_C]
        # lb_bias[case_C] = 0
        ub_slope[case_C] = slope[case_C]
        ub_bias[case_C] = -slope[case_C] * l_in[case_C]

        # ---- Case D (0 <= l < 6 < u) ----
        #   lower: secant from (l, l) to (u, 6)
        #   upper: y <= beta * (x - 6) + 6, beta in [0,1]
        gamma = (6.0 - l_in) / (u_in - l_in)
        lb_slope[case_D] = gamma[case_D]
        lb_bias[case_D] = l_in[case_D] - gamma[case_D] * l_in[case_D]
        ub_slope[case_D] = beta[case_D]
        ub_bias[case_D] = 6.0 - 6.0 * beta[case_D]

        # ---- Case E (l < 0 < 6 < u) ----
        #   lower: secant from (0,0) to (u,6)
        #   upper: secant from (l,0) to (6,6)
        lb_slope[case_E] = m_low[case_E]
        # lb_bias[case_E] = 0
        ub_slope[case_E] = m_up[case_E]
        ub_bias[case_E] = -m_up[case_E] * l_in[case_E]

        # ---- Case F (l >= 6) ----
        #   y = 6
        lb_bias[case_F] = 6.0
        ub_bias[case_F] = 6.0

        return lb, ub, lb_slope, ub_slope, lb_bias, ub_bias

    def backsubstitution(self, constraint: RelationalConstraint) -> None:
        uc_pos = torch.where(constraint.uc_weight > 0, constraint.uc_weight, 0)
        uc_neg = torch.where(constraint.uc_weight < 0, constraint.uc_weight, 0)
        lc_pos = torch.where(constraint.lc_weight > 0, constraint.lc_weight, 0)
        lc_neg = torch.where(constraint.lc_weight < 0, constraint.lc_weight, 0)

        # we need to choose which line in the approximation to use depending on the sign of the weights
        constraint.lc_weight = lc_pos @ self.lb_weight + lc_neg @ self.ub_weight
        constraint.uc_weight = uc_pos @ self.ub_weight + uc_neg @ self.lb_weight
        constraint.lc_bias = constraint.lc_bias + lc_pos @ self.lb_bias + lc_neg @ self.ub_bias
        constraint.uc_bias = constraint.uc_bias + uc_pos @ self.ub_bias + uc_neg @ self.lb_bias
        self.previous.backsubstitution(constraint)



class AbstractFinalLayer(nn.Module):
    def __init__(self, center_label: int, previous: nn.Module):
        super().__init__()
        self.previous = previous
        self.center_label = center_label
        # previous layer is guaranteed to be a Linear layer, so we can get the input size from there
        self.in_dim = previous.out_dim

    def forward(self, x: Bound) -> Bound:
        # calculate bound_center_label - bound_i for all labels i != center_label
        weight = torch.zeros((self.in_dim, self.in_dim))
        weight[:, self.center_label] = 1
        weight -= torch.eye(self.in_dim)
        # remove all zeros row, shape becomes [n-1, n]
        weight = torch.cat((weight[:self.center_label], weight[self.center_label+1:]))
        
        bound = RelationalConstraint(weight, weight, torch.zeros(self.in_dim - 1), torch.zeros(self.in_dim - 1))
        self.backsubstitution(bound)
        return Bound(lb=bound.lc_bias, ub=bound.uc_bias)

    def backsubstitution(self, constraint: RelationalConstraint) -> None:
        self.previous.backsubstitution(constraint)



class AbstractDeepPoly(nn.Module):
    def __init__(self, model: nn.Sequential, center_label: int):
        super().__init__()
        abstract_layers = [AbstractInputLayer()]

        for layer in model:
            if isinstance(layer, nn.Flatten):
                continue  # already included in the input layer
            elif isinstance(layer, nn.Linear):
                abstract_layers.append(AbstractLinearLayer(layer, abstract_layers[-1]))
            elif isinstance(layer, nn.ReLU):
                abstract_layers.append(AbstractReluLayer(False, abstract_layers[-1]))
            elif isinstance(layer, nn.ReLU6):
                abstract_layers.append(AbstractReluLayer(True, abstract_layers[-1]))
            else:
                raise NotImplementedError(f'Unsupported layer type: {type(layer)}')
        
        abstract_layers.append(AbstractFinalLayer(center_label, abstract_layers[-1]))
        self.abstract_transformer = torch.nn.Sequential(*abstract_layers)

    def forward(self, x: Bound) -> Bound:
        return self.abstract_transformer.forward(x)

    def is_verified(self, lb: torch.Tensor, ub: torch.Tensor, epochs: int):
        bound = Bound(lb, ub)
        optimizer = torch.optim.AdamW(self.abstract_transformer.parameters(), lr=5e-1)
        for i in range(epochs):
            optimizer.zero_grad()
            property_bound = self.forward(bound)

            if torch.min(property_bound.lb) >= 0:
                # print(f"Verified!!!!! {i}")
                return True
            
            loss = torch.sum(-property_bound.lb)
            # print("Loss epoch {i}:", loss)
            loss.backward()
            optimizer.step()

        # print(torch.min(property_bound.lb))
        return torch.min(property_bound.lb) >= 0