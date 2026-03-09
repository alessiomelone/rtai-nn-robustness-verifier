"""
This script provides a guided walk-through of the core features of the Gurobi
optimizer using its Python API. It is intended as a practical introduction and
does not reveal any specific solutions related to the project.

The example focuses on a simple production planning problem to demonstrate:
1.  Model and variable creation.
2.  Defining an objective function.
3.  Adding linear and indicator constraints.
4.  Optimizing the model and retrieving the solution.
5.  Common practices and potential quirks.

To run this example, you need to have Gurobi installed and configured.
"""

import gurobipy as gp
from gurobipy import GRB


def main():
    """
    Walks through a simple MILP problem to demonstrate Gurobi features.
    """
    print("--- Gurobi Guided Walk-through ---\n")

    # --------------------------------------------------------------------------
    # 1. Model Creation
    # --------------------------------------------------------------------------
    # Everything in Gurobi starts with a Model object. It is good practice to
    # create an environment first, which can be used to manage parameters for
    # multiple models, but for a single model, you can create it directly.

    # Using a 'with' statement ensures the Gurobi environment is properly managed.
    with gp.Env() as env:
        env.setParam("OutputFlag", 0)  # Silence the solver output
        with gp.Model("production_planning", env=env) as model:
            print("Step 1: Created a Gurobi model.")

            # --------------------------------------------------------------------------
            # 2. Adding Variables
            # --------------------------------------------------------------------------
            # Variables are the unknown quantities you want the solver to determine.
            # Use model.addVar() to create them.
            # Key parameters:
            # - vtype: GRB.CONTINUOUS, GRB.BINARY, GRB.INTEGER
            # - name: A unique string identifier for the variable.
            # - lb, ub: Lower and upper bounds (default is 0 and infinity).

            # Let's model a simple production problem:
            # We produce two products, 'A' and 'B'.
            prod_A = model.addVar(vtype=GRB.CONTINUOUS, name="prod_A", lb=0)
            prod_B = model.addVar(vtype=GRB.CONTINUOUS, name="prod_B", lb=0)

            print("Step 2: Added continuous variables for products A and B.")

            # --------------------------------------------------------------------------
            # 3. Setting the Objective Function
            # --------------------------------------------------------------------------
            # The objective is the function you want to minimize or maximize.
            # It must be a linear or quadratic expression.

            # Let's say profit is $10 for A and $15 for B.
            # We want to MAXIMIZE profit.
            profit_expr = 10 * prod_A + 15 * prod_B
            model.setObjective(profit_expr, GRB.MAXIMIZE)

            print("Step 3: Set the objective to maximize profit.")

            # --------------------------------------------------------------------------
            # 4. Adding Constraints
            # --------------------------------------------------------------------------
            # Constraints define the feasible region for the variables.
            # Use model.addConstr() for general constraints (linear/quadratic). For linear constraints, use model.addLConstr().
            # Note that it does not matter here as Gurobi automatically detects the type, but you may want to use addLConstr for clarity.

            # Constraint 1: Labor hours (A requires 1h, B requires 2h, 40h available)
            model.addConstr(1 * prod_A + 2 * prod_B <= 40, "labor_limit")

            # Constraint 2: Raw materials (A requires 4 units, B requires 3, 120 available)
            model.addLConstr(4 * prod_A + 3 * prod_B <= 120, "material_limit")

            print("Step 4: Added linear constraints for labor and materials.")

            # --------------------------------------------------------------------------
            # 5. Optimizing and Inspecting the Solution
            # --------------------------------------------------------------------------
            print("\n--- Solving the initial LP problem ---")
            model.optimize()

            # It's crucial to check the model's status after optimizing.
            if model.Status == GRB.OPTIMAL:
                print("Optimal solution found!")
                print(f"  - Produce {prod_A.X:.2f} units of A.")
                print(f"  - Produce {prod_B.X:.2f} units of B.")
                print(f"  - Total Profit: ${model.ObjVal:.2f}")
            else:
                print(f"Optimization finished with status: {model.Status}")

            # --------------------------------------------------------------------------
            # 6. Adding Integer/Binary Variables and Indicator Constraints
            # --------------------------------------------------------------------------
            # Now, let's make it a Mixed-Integer LP (MILP).
            # Let's add a business rule: "If we decide to produce product B, we must
            # produce at least 10 units of it."

            print("\nStep 6: Adding a binary variable and an indicator constraint.")

            # A binary variable to represent the decision to produce B.
            produce_B_decision = model.addVar(vtype=GRB.BINARY, name="produce_B_decision")

            # An indicator constraint links the binary variable to a linear constraint.
            # Syntax: model.addGenConstrIndicator(binary_var, bool_value, linear_constraint, name)
            # This means: IF produce_B_decision == 1, THEN prod_B >= 10.
            model.addGenConstrIndicator(
                produce_B_decision, True, prod_B >= 10, name="min_prod_B_if_produced"
            )
            # We also need to link the decision to not producing B
            model.addGenConstrIndicator(
                produce_B_decision, False, prod_B == 0, name="no_prod_B_if_not_produced"
            )

            # --------------------------------------------------------------------------
            # 7. Re-optimizing the MILP
            # --------------------------------------------------------------------------
            print("\n--- Solving the updated MILP problem ---")
            model.optimize()

            if model.Status == GRB.OPTIMAL:
                print("Optimal MILP solution found!")
                print(f"  - Produce {prod_A.X:.2f} units of A.")
                print(f"  - Produce {prod_B.X:.2f} units of B.")
                print(f"  - Total Profit: ${model.ObjVal:.2f}")
                print(f"  - Produce B Decision: {produce_B_decision.X}")
            else:
                print(f"Optimization finished with status: {model.Status}")

            # If you want to run Gurobi with a time limit or other parameters, you can set them before optimizing:
            # model.setParam(GRB.Param.TimeLimit, 60)  # 60 seconds
            # https://support.gurobi.com/hc/en-us/articles/14126085438481-How-do-I-set-parameters-in-Gurobi

            # --------------------------------------------------------------------------
            # 8. Quirks and Important Notes
            # --------------------------------------------------------------------------
            print("\n--- Gurobi Quirks & Tips ---")
            print(
                "- Model Updates: After adding variables or constraints, you may need to\
              call `model.update()` before they are accessible in other parts of the API."
            )
            print(
                "- Saving for Debugging: If you have a complex model, it is incredibly\
              helpful to save it to a file for inspection. You can do this with\
              `model.write('my_model.mps')` or `model.write('my_model.lp').`"
            )
            print(
                "- Parallelism: Gurobi can use multiple threads for a single solve. You can\
              set this with `model.setParam(GRB.Param.Threads, 4)`. If you are solving\
              many independent small problems (like finding lower/upper bounds for\
              different neurons), it can be more efficient to run multiple Gurobi\
              solves in parallel, each using a single thread."
            )
            print(
                "- Feasibility Tolerance: Be mindful of floating-point precision. You can\
              control how strictly Gurobi enforces constraints with `FeasibilityTol`.\
              In our project, we use a value of 1e-6. A larger value can\
              help with numerical issues but may lead to less precise results."
            )
            print(
                "- Warm Starts: If you only change the objective function, Gurobi can often\
              reuse work from the previous solve (a 'warm start'). To do this, simply\
              call setObjective() again and then optimize() without resetting the model."
            )
            print(
                "- Infeasibility: If a model is INFEASIBLE, you can use\
              `model.computeIIS()` to find an Irreducible Inconsistent Subsystem (IIS)\
              to help debug which constraints are conflicting."
            )


if __name__ == "__main__":
    main()
