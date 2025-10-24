from fractions import Fraction
import sympy
from functools import reduce

def simplify_cut(alpha, beta):
    all_fractions = [f for f in alpha if f != 0] + [beta]
    if not all_fractions:
        return alpha, beta

    denominators = [f.denominator for f in all_fractions]
    if len(denominators) == 1:
        l = denominators[0]
    else:
        l = reduce(sympy.lcm, denominators)

    alpha_int = [f * l for f in alpha]
    beta_int = beta * l
    
    all_coeffs_int = [f.numerator for f in alpha_int if f.numerator != 0] + [beta_int.numerator]
    if not all_coeffs_int:
        return alpha, beta
        
    if len(all_coeffs_int) == 1:
        g = abs(all_coeffs_int[0])
    else:
        g = reduce(sympy.gcd, all_coeffs_int)
        
    if g == 0:
        return alpha, beta

    alpha_simplified = [f / g for f in alpha_int]
    beta_simplified = beta_int / g
    
    return alpha_simplified, beta_simplified

def convert_to_standard_form(A_ineq, b_ineq, c_objective):
    """
    Converts a canonical form LP (max c'x, Ax <= b, x >= 0) into standard form
    using exact fraction arithmetic.
    
    Returns:
        A_std (list of lists of Fractions): Standard form constraint matrix.
        b_std (list of Fractions): Standard form RHS vector.
        c_std (list of Fractions): Standard form minimization objective vector.
    """
    m, n = len(A_ineq), len(A_ineq[0]) if A_ineq else 0
    
    A_std = []
    for i in range(m):
        row = list(A_ineq[i]) + [Fraction(1) if i == j else Fraction(0) for j in range(m)]
        A_std.append(row)
        
    b_std = list(b_ineq)
    
    c_std = list(c_objective) + [Fraction(0)] * m
    
    return A_std, b_std, c_std

def transform_cut_to_original_space(cut_coeffs, A_orig, b_orig):
    n_decision_vars = len(A_orig[0]) if A_orig else 0
    
    a_x = cut_coeffs[:n_decision_vars]
    a_s = cut_coeffs[n_decision_vars:]
    
    A_orig_T = [list(col) for col in zip(*A_orig)]
    
    # alpha = A_orig_T @ a_s - a_x
    # Compute A_orig_T @ a_s
    AT_s = [Fraction(0)] * n_decision_vars
    for j in range(n_decision_vars):
        for i in range(len(a_s)):
            AT_s[j] += A_orig_T[j][i] * a_s[i]
            
    alpha = [AT_s[j] - a_x[j] for j in range(n_decision_vars)]
    
    # beta = b_orig_T @ a_s - 1
    beta = Fraction(0)
    for i in range(len(a_s)):
        beta += b_orig[i] * a_s[i]
    beta -= 1
    
    return alpha, beta