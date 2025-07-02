
from itertools import product
from multiprocessing import Pool, cpu_count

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
        
        return best_value, best_assignment
    
    def find_minimum(self):
        return self.find_minmax('min')

    def find_maximum(self):
        return self.find_minmax('max')

    def __repr__(self):
        terms_str = " ".join(
          f"{'+ ' if coeff >= 0 else '- '}{coeff:.3f}x{'x'.join(map(str, vars_set))}" 
          for vars_set, coeff in self.terms.items()
        )
        return f"f = {terms_str}"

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
  n = max([max(k) if len(k) > 0 else 0 for k in f.terms.keys()]) # max variable index
  m = n + 1

  while True:
    k = next((x for x in f.terms.keys() if len(x) > 2), -1)

    if k == -1: 
      break

    a = f.terms[k]
    d = len(k)
    n_d = (d - 1) // 2

    if a > 0:
      # add n_d new terms 
      for i in range(1, n_d + 1):
        w_i = m
        m += 1

        c_id = 1 if (d % 2 == 1 and i == n_d) else 2

        f.add_term(a * (2 * i * c_id - 1), (w_i,))
        # add S1
        for s in range(d):
          f.add_term(-a * c_id, (k[s], w_i))
      # add a*S2
      for i in range(d-1):
        for j in range(i+1, d):
          vv = tuple(sorted((k[i], k[j])))
          f.add_term(a, vv)
    else:
      w = m
      m += 1
      f.add_term(-a * (d-1), (w,))
      for s in range(d):
        f.add_term(a, (k[s], w))

    f.remove_term(k)

  return f
