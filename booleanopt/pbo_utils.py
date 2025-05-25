
from itertools import product

class PseudoBooleanFunction:
    def __init__(self):
        self.terms = {}

    def add_term(self, coeff, variables):
        variables = tuple(sorted(variables))
        if coeff == 0: 
            self.terms.pop(variables)
        else:
            self.terms[variables] = coeff

    def evaluate(self, assignment):
        result = 0
        for vars_set, coeff in self.terms.items():
            product = coeff
            for var in vars_set:
                x = assignment.get(var, 0)
                product *= x if x != -1 else 0
            result += product
        return result

    def find_minmax(self, min_or_max = 'min'):
        variables = set(var for term in self.terms.keys() for var in term)
        best_value = float("inf") if min_or_max == 'min' else -float("inf")
        best_assignment = None

        for values in product([0, 1], repeat=len(variables)):
            assignment = dict(zip(sorted(variables), values))
            value = self.evaluate(assignment)

            if min_or_max == 'min':
                if value < best_value:
                    best_value = value
                    best_assignment = assignment
            else:
                if value > best_value:
                    best_value = value
                    best_assignment = assignment

        return best_value, best_assignment
    
    def find_minimum(self):
        return self.find_minmax('min')

    def find_maximum(self):
        return self.find_minmax('max')

    def __repr__(self):
        terms_str = " + ".join(f"{coeff}x{'x'.join(map(str, vars_set))}" 
                               for vars_set, coeff in self.terms.items())
        return f"f = {terms_str}"

def reduce_min(f: PseudoBooleanFunction):
  M = 1 + sum([abs(v) for v in f.terms.values()])
  n = max([max(k) for k in f.terms.keys()])
  m = n

  # While there exists a subset S* ⊆ V for which |S*| > 2 and c_S* != 0 repeat:
  while True:
    k = next((x for x in f.terms.keys() if len(x) > 2), -1)

    if k == -1: 
      break

    # Choose two elements i and j from S∗ and update
    i, j = k[0], k[1]

    # print("Chosen i, j = ", (i, j))

    f.add_term(f.terms.get((i, j), 0) + M, (i, j)) 
    f.add_term(3 * M, (m + 1,)) 
    f.add_term(-2 * M, (i, m + 1)) 
    f.add_term(-2 * M, (j, m + 1)) 

    terms = f.terms.copy()

    # Find terms with both i and j:
    for term in terms:
      if i in term and j in term and term != (i, j):
        # Replace i and j with new auxillary variable m + 1
        c = terms[term]
        f.add_term(0, term)
        new_term = tuple((x for x in term if x != i and x != j)) + (m + 1,)
        f.add_term(c, new_term)

    m += 1

  return f
