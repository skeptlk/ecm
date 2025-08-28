from .modifier import untrim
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

def correct_n1_scalar(n1: float, tat: float, n1_mod: int = 0):
  theta = (tat + 273.15) / 288.15

  exp = 0.47

  n1_levels_untrimmed = untrim(n1_levels, n1_mod)

  for i in range(2):
    n1r2 = n1 / (theta ** exp)

    # interpolate exponent between points
    exp = np.interp(n1r2, n1_levels_untrimmed, exp_n1)

  return n1r2

correct_n1 = np.vectorize(correct_n1_scalar)