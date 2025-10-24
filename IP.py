from pyscipopt import Model, quicksum, SCIP_PARAMSETTING
from cuts import convert_to_standard_form, transform_cut_to_original_space, simplify_cut
from CGF import pi_gmi, fractional_part
from simplex import get_optimal_simplex_tableau
import numpy as np
from fractions import Fraction
import torch
import torch.nn as nn

class CutScoringPolicyMLP(nn.Module):
    def __init__(self, input=2, layer1=10, layer2=10, output=1):
        super(CutScoringPolicyMLP, self).__init__()
        self.batch_norm = nn.BatchNorm1d(input)
        self.layer1 = nn.Linear(input, layer1)
        self.layer2 = nn.Linear(layer1, layer2)
        self.layer3 = nn.Linear(layer2, output)
        self.relu = nn.ReLU()

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        if x.ndim == 1:
            x = x.view(1, -1)
            
        out = self.batch_norm(x)
        out = self.relu(self.layer1(out))
        out = self.relu(self.layer2(out))
        out = self.layer3(out)
        # Hard clipped in [0,1]
        scores = out.clamp(min=0.0, max=1.0)
        return scores

class IP:
    def __init__(self, A, b, c, L=None, U=None):
        self.A_orig = [[Fraction(v) for v in r] for r in A]
        self.b_orig = [Fraction(v) for v in b]
        self.c_orig = [Fraction(v) for v in c]
        self.n_vars = len(self.c_orig)
        self.n_constraints = len(self.b_orig)

        self.cuts = [] 

        self.L_orig = [Fraction(v) for v in L] if L is not None else [Fraction(0)] * self.n_vars
        self.U_orig = [Fraction(v) if np.isfinite(v) else np.inf for v in U] if U is not None else [np.inf] * self.n_vars

    def reset(self):
        self.cuts = []
    
    def get_tableau(self):
        A_ineq = self.A_orig + [cut['alpha'] for cut in self.cuts]
        b_ineq = self.b_orig + [cut['beta'] for cut in self.cuts]

        A_std, b_std, c_std = convert_to_standard_form(A_ineq, b_ineq, self.c_orig)
        
        n_std_vars = len(c_std)
        L_std = [Fraction(0)] * n_std_vars
        U_std = [np.inf] * n_std_vars

        # Always use fractions for the tableau computation
        tableau_result = get_optimal_simplex_tableau(c_std, A_std, b_std, L_std, U_std, use_fractions=True)
        return tableau_result
        
    def get_all_gmi_cuts(self):
        tableau_std = self.get_tableau()
        if not tableau_std or not tableau_std['used_exact_arithmetic']:
            return []

        A_ineq_current = self.A_orig + [cut['alpha'] for cut in self.cuts]
        b_ineq_current = self.b_orig + [cut['beta'] for cut in self.cuts]
        
        x_lp_solution = tableau_std['solution'][:self.n_vars]
        c_float = np.array([float(v) for v in self.c_orig])
        c_norm = np.linalg.norm(c_float)

        candidate_rows = self._get_candidate_rows_from_tableau(tableau_std)
        if not candidate_rows:
            return []

        all_cuts = []
        for row_info in candidate_rows:
            n_decision_vars = self.n_vars
            n_slacks = len(A_ineq_current)
            is_integer_mask = [True] * n_decision_vars + [False] * n_slacks

            ray = row_info['transformed_ray']
            if len(ray) != len(is_integer_mask):
                raise ValueError("ray and is_integer_mask must have the same length")

            from CGF import pi_gmi_mip
            pi_coeffs = pi_gmi_mip(row_info['f0'], ray, is_integer_mask)
            if all(c == 0 for c in pi_coeffs):
                continue
            
            alpha_frac, beta_frac = transform_cut_to_original_space(pi_coeffs, A_ineq_current, b_ineq_current)
            
            alpha_simpl, beta_simpl = alpha_frac, beta_frac

            alpha_float = np.array([float(v) for v in alpha_simpl])
            beta_float = float(beta_simpl)
            alpha_norm = np.linalg.norm(alpha_float)

            if alpha_norm > 1e-9:
                efficacy = (np.dot(alpha_float, x_lp_solution) - beta_float) / alpha_norm
                if c_norm > 1e-9:
                    parallelism = abs(np.dot(alpha_float, c_float)) / (alpha_norm * c_norm)
                else:
                    parallelism = 0.0
            else:
                efficacy = 0.0
                parallelism = 0.0

            all_cuts.append({
                'alpha': alpha_simpl,
                'beta': beta_simpl,
                'efficacy': efficacy,
                'parallelism': parallelism
            })
        return all_cuts

    def select_and_add_cuts(self, policy, k=1):
        """Generates all possible GMI cuts, scores them using a policy, and adds the top k."""
        all_possible_cuts = self.get_all_gmi_cuts()
        if not all_possible_cuts:
            return []

        metrics = [(cut['efficacy'], cut['parallelism']) for cut in all_possible_cuts]

        with torch.no_grad(): # Disable gradient calculation for inference
            metrics_tensor = torch.tensor(metrics, dtype=torch.float32)
            scores_tensor = policy.forward(metrics_tensor)
            scores = scores_tensor.numpy().flatten()

        for i, cut in enumerate(all_possible_cuts):
            cut['score'] = scores[i]

        sorted_cuts = sorted(all_possible_cuts, key=lambda x: x['score'], reverse=True)

        cuts_to_add = sorted_cuts[:k]
        for cut in cuts_to_add:
            self.cuts.append({key: val for key, val in cut.items() if key != 'score'})
        
        return cuts_to_add
        
    def _get_candidate_rows_from_tableau(self, tableau_result):
        tableau_fractions = tableau_result['tableau_fractions']
        basic_vars = tableau_result['basic_vars']

        basic_values = {b_var: tableau_fractions[i][-1] for i, b_var in enumerate(basic_vars)}

        candidate_info_list = []
        for i, b_var in enumerate(basic_vars):
            if b_var >= self.n_vars:
                continue

            f0 = fractional_part(basic_values.get(b_var, Fraction(0)))
            if f0 != 0:
                # Build r = - (B^{-1}A) row, and zero out all basic columns
                full_row = tableau_fractions[i][:-1]
                ray = [Fraction(0)] * len(full_row)
                for j, val in enumerate(full_row):
                    if j in basic_vars:
                        continue
                    ray[j] = -val

                candidate_info_list.append({
                    'row_index': i,
                    'f0': f0,
                    'transformed_ray': ray
                })
        return candidate_info_list

    def solve_milp(self):
        """Solve using vanilla branch-and-bound (no presolving, heuristics, cuts, or propagation)."""
        vanilla_model = Model("VanillaBB")
        vanilla_model.hideOutput()
        
        vanilla_vars = [
            vanilla_model.addVar(name=f"x{i}", vtype="I", lb=float(self.L_orig[i]), ub=float(self.U_orig[i]))
            for i in range(self.n_vars)
        ]
        
        vanilla_model.setObjective(
            quicksum(float(self.c_orig[i]) * vanilla_vars[i] for i in range(self.n_vars)),
            "maximize"
        )
        
        for i in range(self.n_constraints):
            vanilla_model.addCons(
                quicksum(float(self.A_orig[i][j]) * vanilla_vars[j] for j in range(self.n_vars)) <= float(self.b_orig[i]),
                name=f"orig_c{i}"
            )

        for i, cut in enumerate(self.cuts):
            alpha = cut['alpha']
            beta = cut['beta']
            vanilla_model.addCons(
                quicksum(float(alpha[j]) * vanilla_vars[j] for j in range(self.n_vars)) <= float(beta),
                name=f"cut{i}"
            )
        
        vanilla_model.setPresolve(SCIP_PARAMSETTING.OFF)
        vanilla_model.setHeuristics(SCIP_PARAMSETTING.OFF)
        vanilla_model.setSeparating(SCIP_PARAMSETTING.OFF)
        vanilla_model.disablePropagation()
        
        vanilla_model.optimize()
        
        if vanilla_model.getStatus() == 'optimal':
            stats = {
                'obj_val': vanilla_model.getObjVal(),
                'solution': {f'x{i}': vanilla_model.getVal(var) for i, var in enumerate(vanilla_vars)},
                'nodes': vanilla_model.getNTotalNodes()
            }
            return stats
        
        return None
