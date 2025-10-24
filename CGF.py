from fractions import Fraction

def fractional_part(x):
    """Compute fractional part [x] = x - floor(x) for Fraction"""
    from math import floor
    if isinstance(x, Fraction):
        return x - Fraction(floor(x))
    elif isinstance(x, float):
        return x - floor(x)
    else:
        raise TypeError(f"Expected Fraction or float, got {type(x)}")

def pi_gomory(f, rays):
    """
    Gomory fractional cut generating function: π_Gomory(r) = [r] / [f]
    Uses exact fraction arithmetic. This is a single-row CGF and only accepts single-row input.
    """
    if len(rays) > 1:
        raise ValueError("pi_gomory only supports single-row cuts")
    
    if not rays:
        raise ValueError("No rays provided")
    
    if not isinstance(f, Fraction):
        raise TypeError(f"Expected Fraction, got {type(f)}")
    
    f_part = fractional_part(f)
    
    if f_part == 0:
        raise ValueError("f must have non-zero fractional part")
    
    coefficients = []
    ray = rays[0]
    
    for r in ray:
        if not isinstance(r, Fraction):
            raise TypeError(f"Expected Fraction, got {type(r)}")
        
        if r == 0:
            coefficients.append(Fraction(0))
            continue
            
        r_part = fractional_part(r)
        coeff = r_part / f_part
        coefficients.append(coeff)
    
    return coefficients

def pi_gmi(f, rays):
    """
    Gomory mixed-integer (GMI) cut generating function.
    Assumes the input ray has been pre-processed for bounded variables.
    
    π_GMI(r) = [r] / [f]           if [r] <= [f]
             = (1 - [r]) / (1 - [f]) if [r] > [f]
    """
    if len(rays) != 1:
        raise ValueError("pi_gmi only supports single-row cuts")
    
    ray = rays[0]
    if not isinstance(f, Fraction):
        raise TypeError(f"Expected f to be a Fraction, got {type(f)}")
    
    f_part = fractional_part(f)
    
    if f_part == 0:
        return [Fraction(0)] * len(ray)
    
    if f_part == 1:
        f_part = Fraction(0)

    coefficients = []
    one_minus_f_part = Fraction(1) - f_part
    
    for r in ray:
        if not isinstance(r, Fraction):
            raise TypeError(f"Expected ray elements to be Fractions, got {type(r)}")

        if r == 0:
            coefficients.append(Fraction(0))
            continue
            
        r_part = fractional_part(r)
        
        if r_part <= f_part:
            coeff = r_part / f_part if f_part != 0 else Fraction(0)
        else:
            coeff = (Fraction(1) - r_part) / one_minus_f_part if one_minus_f_part != 0 else Fraction(0)
            
        coefficients.append(coeff)
    
    return coefficients

def pi_gmi_mip(f, ray, is_integer_mask):
    if not isinstance(f, Fraction):
        raise TypeError(f"Expected f to be a Fraction, got {type(f)}")
    if len(ray) != len(is_integer_mask):
        raise ValueError("ray and is_integer_mask must have the same length")

    f_part = fractional_part(f)
    if f_part == 0:
        return [Fraction(0)] * len(ray)

    one_minus_f = Fraction(1) - f_part
    coeffs = []
    for r, is_int in zip(ray, is_integer_mask):
        if not isinstance(r, Fraction):
            raise TypeError(f"Expected ray elements to be Fractions, got {type(r)}")

        if r == 0:
            coeffs.append(Fraction(0))
            continue

        if is_int:
            r_part = fractional_part(r)
            a = r_part / f_part if f_part != 0 else Fraction(0)
            b = (Fraction(1) - r_part) / one_minus_f if one_minus_f != 0 else Fraction(0)
            coeffs.append(a if a <= b else b)
        else:
            if r > 0:
                coeffs.append(r / f_part)
            else:
                coeffs.append((-r) / one_minus_f)
    return coeffs
