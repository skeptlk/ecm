import numpy as np
import bisect

alt = [4000, 4493, 4587, 4757, 4880, 5000, 5081, 5400]

trim_levels = np.array([
  [0,   0,    0,    0,    0,    0,    0,    0],
  [0,  10.6, 10.6, 10.6, 11.6, 13.6, 15.6, 15.6],
  [0,  16.9, 16.9, 16.9, 18.9, 21.9, 26.9, 26.9],
  [0,  22.4, 22.4, 22.4, 25.4, 30.4, 37.4, 37.4],
  [0,  27.7, 28.7, 28.7, 32.7, 39.7, 47.7, 47.7],
  [0,  33.3, 34.3, 35.3, 39.3, 47.3, 56.3, 56.3],
  [0,  38.6, 40.6, 40.6, 45.6, 55.6, 66.6, 66.6],
  [0,  45.9, 46.9, 46.9, 52.9, 63.6, 75.9, 75.9]
])

def apply_n1_trim(n1: list, n1mod: int):
  if n1mod < 1 or n1mod > len(trim_levels):
    return n1

  n1rpm = n1 * 53.82
  
  trim = trim_levels[n1mod]

  def transform(n1rpm: int):
    closest_i = bisect.bisect_right(alt, n1rpm)
    
    if closest_i == 0:
      return 0
    if closest_i == len(alt):
      return trim[-1]

    x0 = alt[closest_i - 1]
    x1 = alt[closest_i]

    y0 = trim[closest_i - 1]
    y1 = trim[closest_i]

    k = (y0 - y1) / (x0 - x1)
    y = k * (n1rpm - x0) + y0

    return y 

  n1transform = np.vectorize(transform)  

  return (n1rpm + n1transform(n1rpm)) / 53.82
