import numpy as np
from fractions import Fraction
from ortools.linear_solver import pywraplp
import sympy

def get_optimal_simplex_tableau(c, A, b, L=None, U=None, tolerance=1e-9, use_fractions=None):
    if isinstance(A, list) and A and isinstance(A[0], list) and A[0] and isinstance(A[0][0], Fraction):
        A_float = np.array([[float(v) for v in r] for r in A])
    else:
        A_float = np.array(A)

    if isinstance(b, list) and b and isinstance(b[0], Fraction):
        b_float = np.array([float(v) for v in b])
    else:
        b_float = np.array(b)

    if isinstance(c, list) and c and isinstance(c[0], Fraction):
        c_float = np.array([float(v) for v in c])
    else:
        c_float = np.array(c)
    
    m, n = A_float.shape
    
    if L is None:
        L = np.zeros(n)
    else:
        L = np.array(L)
    
    if U is None:
        U = np.full(n, np.inf)
    else:
        U = np.array(U)
    
    if len(L) != n or len(U) != n:
        raise ValueError(f"Bounds must have length {n} to match number of variables")
    
    if np.any(L > U):
        raise ValueError("Lower bounds must not exceed upper bounds")
    
    should_use_fractions = use_fractions
    if should_use_fractions is None:
        A_is_int = np.allclose(A_float, np.round(A_float))
        b_is_int = np.allclose(b_float, np.round(b_float))
        should_use_fractions = A_is_int and b_is_int

    x_opt, z_opt, solver, variables = _solve_with_ortools_bounded(c_float, A_float, b_float, L, U)

    basic_vars_indices = []
    nonbasic_lower_indices = []
    nonbasic_upper_indices = []
    
    for j in range(len(variables)):
        status = variables[j].basis_status()
        if status == pywraplp.Solver.BASIC:
            basic_vars_indices.append(j)
        elif status == pywraplp.Solver.AT_LOWER_BOUND:
            nonbasic_lower_indices.append(j)
        elif status == pywraplp.Solver.AT_UPPER_BOUND:
            nonbasic_upper_indices.append(j)
        else:
            basic_vars_indices.append(j)

    if len(basic_vars_indices) < m:
        candidates = []
        for j in range(len(variables)):
            if j not in basic_vars_indices:
                if j in nonbasic_lower_indices and abs(variables[j].solution_value() - L[j]) < tolerance:
                    candidates.append(j)
                elif j in nonbasic_upper_indices and abs(variables[j].solution_value() - U[j]) < tolerance:
                    candidates.append(j)
        
        current_basis_matrix = A_float[:, basic_vars_indices]
        
        for cand_idx in candidates:
            if len(basic_vars_indices) == m:
                break
            
            candidate_col = A_float[:, cand_idx].reshape(-1, 1)
            test_matrix = np.hstack([current_basis_matrix, candidate_col])
            
            if np.linalg.matrix_rank(test_matrix.astype(float), tol=tolerance) == len(basic_vars_indices) + 1:
                basic_vars_indices.append(cand_idx)
                current_basis_matrix = test_matrix
                if cand_idx in nonbasic_lower_indices:
                    nonbasic_lower_indices.remove(cand_idx)
                elif cand_idx in nonbasic_upper_indices:
                    nonbasic_upper_indices.remove(cand_idx)

    if len(basic_vars_indices) != m:
        raise ValueError(f"Failed to construct a complete basis. Found {len(basic_vars_indices)} independent variables, but expected {m}.")

    nonbasic_vars = nonbasic_lower_indices + nonbasic_upper_indices
    
    if should_use_fractions:
        tableau_float_from_frac, tableau_fractions = _compute_tableau_fractions_sympy(A, b, basic_vars_indices, m, n)
        tableau_to_return = tableau_float_from_frac
    else:
        tableau_to_return = _compute_tableau_float(A_float, b_float, basic_vars_indices, m, n)
        tableau_fractions = None

    bounds_info = {'lower': L, 'upper': U}
    
    return {
        'tableau': tableau_to_return,
        'tableau_fractions': tableau_fractions,
        'basic_vars': basic_vars_indices,
        'nonbasic_vars': nonbasic_vars,
        'nonbasic_lower_vars': nonbasic_lower_indices,
        'nonbasic_upper_vars': nonbasic_upper_indices,
        'variable_bounds': bounds_info,
        'solution': x_opt,
        'optimal_value': z_opt,
        'used_exact_arithmetic': should_use_fractions
    }

def _solve_with_ortools_bounded(c, A, b, L, U):
    m, n = A.shape
    solver = pywraplp.Solver.CreateSolver('GLOP')
    if not solver: 
        raise RuntimeError("GLOP solver not available.")

    x = []
    for j in range(n):
        lower_val = L[j]
        upper_val = U[j]

        lower_bound = -solver.infinity() if lower_val == -np.inf else float(lower_val)
        upper_bound = solver.infinity() if upper_val == np.inf else float(upper_val)
        
        var = solver.NumVar(lower_bound, upper_bound, f'x_{j}')
        x.append(var)
    
    for i in range(m):
        constraint = solver.RowConstraint(float(b[i]), float(b[i]), f'c_{i}')
        for j in range(n):
            constraint.SetCoefficient(x[j], float(A[i, j]))
    
    objective = solver.Objective()
    for j in range(n):
        objective.SetCoefficient(x[j], float(c[j]))
    objective.SetMaximization()
    
    status = solver.Solve()
    
    if status != pywraplp.Solver.OPTIMAL:
        raise ValueError(f"LP could not be solved to optimality. Status: {status}")
        
    x_opt = np.array([var.solution_value() for var in x])
    z_opt = solver.Objective().Value()
    
    return x_opt, z_opt, solver, x

def _compute_tableau_fractions_sympy(A, b, basic_vars, m, n):
    def _sympy_to_fraction(val):
        if isinstance(val, sympy.Rational):
            return Fraction(val.p, val.q)
        else:
            return Fraction(str(val))

    A_sym = sympy.Matrix(A)
    b_sym = sympy.Matrix(b)
    
    B_sym = A_sym.extract(range(m), basic_vars)
    
    try:
        B_inv_sym = B_sym.inv()
    except Exception as e:
         raise ValueError(f"Matrix is singular and cannot be inverted (error from sympy: {e}).")

    tableau_A_sym = B_inv_sym * A_sym
    tableau_b_sym = B_inv_sym * b_sym
    
    tableau_frac = []
    for i in range(m):
        row = [_sympy_to_fraction(val) for val in tableau_A_sym.row(i)]
        row.append(_sympy_to_fraction(tableau_b_sym[i]))
        tableau_frac.append(row)
        
    tableau_float = np.array([[float(f) for f in row] for row in tableau_frac])
    return tableau_float, tableau_frac

def _compute_tableau_float(A, b, basic_vars, m, n):
    B = A[:, basic_vars]
    try:
        B_inv = np.linalg.inv(B)
    except np.linalg.LinAlgError:
        raise ValueError("Matrix is singular and cannot be inverted (detected by numpy).")
    tableau = np.zeros((m, n + 1))
    tableau[:, :n] = B_inv @ A
    tableau[:, n] = B_inv @ b
    return tableau

def _solve_with_ortools(c, A, b):
    n = A.shape[1]
    L = np.zeros(n)
    U = np.full(n, np.inf)
    return _solve_with_ortools_bounded(c, A, b, L, U)


def get_basic_variable_values(tableau_result):
    use_fractions = tableau_result['used_exact_arithmetic']
    tableau = tableau_result['tableau_fractions'] if use_fractions else tableau_result['tableau']
    basic_vars = tableau_result['basic_vars']
    nonbasic_lower = tableau_result['nonbasic_lower_vars']
    nonbasic_upper = tableau_result['nonbasic_upper_vars']
    bounds = tableau_result['variable_bounds']
    
    basic_values = {}
    
    for i, basic_var_idx in enumerate(basic_vars):
        value = tableau[i][-1]
        
        for j in nonbasic_lower:
            if bounds['lower'][j] is not None and bounds['lower'][j] != 0:
                value -= tableau[i][j] * bounds['lower'][j]
        
        for j in nonbasic_upper:
            if bounds['upper'][j] is not None:
                value -= tableau[i][j] * bounds['upper'][j]
        
        basic_values[basic_var_idx] = value
    
    return basic_values
