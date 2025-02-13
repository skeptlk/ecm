import bisect
import numpy as np 

n1_levels = [
  0.,             1552.500,       2070.000,       2587.500,  
  3105.000,       3622.500,       4140.000,       4657.500,  
  4800.000,       4916.250,       5071.500,       5123.250,  
  5175.000,       5226.750,       6210.000
]

exp_n1 =  [
  .5000000,       .5000000,       .4980000,       .4950000,  
  .4930000,       .4910000,       .4880000,       .4840000,  
  .4800000,       .4750000,       .4520000,       .4410000,  
  .4200000,       .4170000,       .4170000
]

def correct_n1(n1: float, tat: float):
  theta = (tat + 273.15) / 288.15

  exp = 0.47

  for i in range(2):
    n1r2 = n1 / (theta ** exp)
    closest_i = bisect.bisect_right(n1_levels, n1r2)
    
    # interpolate exponent between points
    exp0 = exp_n1[closest_i - 1]

    x0 = n1_levels[closest_i - 1]
    x1 = n1_levels[closest_i]

    exp0 = exp_n1[closest_i - 1]
    exp1 = exp_n1[closest_i]

    k = (exp0 - exp1) / (x0 - x1)
    exp = k * (n1r2 - x0) + exp0

  return n1r2

correct_n1_vector = np.vectorize(correct_n1)
