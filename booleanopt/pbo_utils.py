
from itertools import product, combinations
from multiprocessing import Pool, cpu_count
from collections import defaultdict

class PseudoBooleanFunction:
    def __init__(self):
        self.terms = {}

    def add_term(self, coeff, variables):
        variables = tuple(sorted(variables))
        if variables in self.terms:
            self.terms[variables] += coeff
        else:
            self.terms[variables] = coeff

    def remove_term(self, variables):
        variables = tuple(sorted(variables))
        self.terms.pop(variables)

    def evaluate(self, assignment):
        result = 0
        for vars_set, coeff in self.terms.items():
            product = coeff
            for var in vars_set:
                x = assignment.get(var, 0)
                product *= x if x != -1 else 0
            result += product
        return result

    def find_minmax(self, min_or_max='min', chunk_size=100000):
        variables = sorted(set(var for term in self.terms.keys() for var in term))
        n_vars = len(variables)
        
        def assignment_generator():
            for values in product([0, 1], repeat=n_vars):
                yield dict(zip(variables, values))
        
        compare = (lambda x, y: x < y) if min_or_max == 'min' else (lambda x, y: x > y)
        initial_best = (float('inf'), None) if min_or_max == 'min' else (-float('inf'), None)
        
        with Pool(cpu_count()) as pool:
            best_value, best_assignment = initial_best
            # Process in chunks to reduce communication overhead
            chunk = []
            for assignment in assignment_generator():
                chunk.append(assignment)
                if len(chunk) >= chunk_size:
                    results = pool.map(self.evaluate, chunk)
                    for value, assignment in zip(results, chunk):
                        if compare(value, best_value):
                            best_value, best_assignment = value, assignment
                    chunk = []
            
            if chunk:
                results = pool.map(self.evaluate, chunk)
                for value, assignment in zip(results, chunk):
                    if compare(value, best_value):
                        best_value, best_assignment = value, assignment
        
        return best_value, [v for _, v in sorted(best_assignment.items())]
    
    def find_minimum(self):
        return self.find_minmax('min')

    def find_maximum(self):
        return self.find_minmax('max')

    def is_submodular(self, verbose=False, tol=1e-12):
        """
        Check submodularity of the pseudo-Boolean function.

        Submodularity condition:
            For every unordered pair (i, j),
            sum of coefficients of all monomials containing both i and j <= 0.
        """

        # Accumulate pairwise sums
        pair_sum = defaultdict(float)

        # Also keep track of which terms contribute to each pair
        pair_terms = defaultdict(list)

        for vars_, coeff in self.terms.items():
            if len(vars_) < 2:
                continue

            for i, j in combinations(vars_, 2):
                pair_sum[(i, j)] += coeff
                pair_terms[(i, j)].append((vars_, coeff))

        violated = False

        for (i, j), s in pair_sum.items():
            if s > tol:
                violated = True
                if verbose:
                    print(f"Non-submodular pair ({i}, {j}): sum = {s}")
                    print("  Contributing terms:")
                    for vars_, coeff in pair_terms[(i, j)]:
                        print(f"    coeff={coeff:+g}, vars={vars_}")
                    print()

        return not violated

    def __repr__(self):
        terms_str = " ".join(
          f"{'+' if coeff >= 0 else ''}{coeff:.3f}{'x' if len(vars_set) > 0 else ''}{'x'.join(map(str, vars_set))}" 
          for vars_set, coeff in self.terms.items()
        )
        return f"f = {terms_str}"

def reduce_cubic(f: PseudoBooleanFunction):
    next_var = max(max(k) for k in f.terms if k) + 1
    aux_map = {}

    for vars, coef in list(f.terms.items()):
        if len(vars) != 3:
            continue

        x0, x1, x2 = vars
        pair = (x0, x1)

        if pair not in aux_map:
            y = next_var
            next_var += 1
            aux_map[pair] = y

            M = abs(coef) + 1

            # Rosenberg penalty
            f.add_term(M, (x0, x1))
            f.add_term(-2 * M, (x0, y))
            f.add_term(-2 * M, (x1, y))
            f.add_term(3 * M, (y,))
        else:
            y = aux_map[pair]

        # replace cubic
        f.remove_term(vars)
        f.add_term(coef, (y, x2))

    return f

def reduce_min(f: PseudoBooleanFunction):
  M = 1 + sum([abs(v) for v in f.terms.values()])
  n = max([max(k) if len(k) > 0 else 0 for k in f.terms.keys()])
  m = n

  # While there exists a subset S* ⊆ V for which |S*| > 2 and c_S* != 0 repeat:
  while True:
    k = next((x for x in f.terms.keys() if len(x) > 2), -1)

    if k == -1: 
      break

    # Choose two elements i and j from S∗ and update
    i, j = k[0], k[1]

    f.add_term(M, (i, j)) 
    f.add_term(3 * M, (m + 1,)) 
    f.add_term(-2 * M, (i, m + 1)) 
    f.add_term(-2 * M, (j, m + 1)) 

    # Find terms with both i and j:
    for term in list(f.terms.keys()):
      if i in term and j in term and term != (i, j):
        # Replace i and j with new auxillary variable m + 1
        c = f.terms[term]
        f.remove_term(term)
        new_term = tuple((x for x in term if x != i and x != j)) + (m + 1,)
        f.add_term(c, new_term)

    m += 1

  return f

def quadratization_ishikawa(f: PseudoBooleanFunction):
    # determine next free variable index
    max_var = 0
    for k in f.terms:
        if k:
            max_var = max(max_var, max(k))
    m = max_var + 1

    while True:
        # find a higher-order term
        term = next((k for k in f.terms if len(k) > 2), None)
        if term is None:
            break

        a = f.terms[term]
        d = len(term)

        if a < 0:
            # one auxiliary variable
            w = m
            m += 1

            f.add_term(-a * (d - 1), (w,))
            for x in term:
                f.add_term(a, (x, w))

        else:
            # positive coefficient
            n_d = (d - 1) // 2

            # add S2 term once
            for i in range(d - 1):
                for j in range(i + 1, d):
                    f.add_term(a, (term[i], term[j]))

            for i in range(1, n_d + 1):
                w = m
                m += 1

                c_id = 1 if (d % 2 == 1 and i == n_d) else 2

                f.add_term(a * (2 * i * c_id - 1), (w,))
                for x in term:
                    f.add_term(-a * c_id, (x, w))

        f.remove_term(term)

    return f

def quadratization_ishikawa2(f: PseudoBooleanFunction):
    max_var = 0
    for k in f.terms:
        if k:
            max_var = max(max_var, max(k))
    m = max_var + 1

    while True:
        term = next((k for k in f.terms if len(k) > 2), None)
        if term is None:
            break

        a = f.terms[term]
        d = len(term)
        k = (d - 1) // 2

        if a < 0:
            w = m
            m += 1

            f.add_term(-a * (d - 1), (w,))
            for x in term:
                f.add_term(a, (x, w))
        else:
            # k new terms
            for j in range(1, k + 1):
                w = m
                m += 1

                f.add_term(a * (4 * j - 1), (w,))
                for x in term:
                    f.add_term(-a, (x, w))

            ro = 2 * k + 2 - d
            assert ro == 0 or ro == 1

            if ro == 1:
                for x in term:
                    f.add_term(a, (x,))
                f.add_term(a * (-d + 1), ())

        f.remove_term(term)

    return f
