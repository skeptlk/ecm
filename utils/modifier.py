import numpy as np
import bisect

# FROM PIP s427

rpm_levels_5b = np.array([
  72.00000,       82.00000,       84.00000,       85.00000,
  87.00000,       89.00000,       92.00000,       96.00000,
  96.72000,       97.70000,       101.0000
]) * 51.75

n1_trim_levels_5b = np.array([
  [0.00, 1.20, 1.42, 1.48, 1.50, 1.36, 1.02, 0.36, 0.24, 0.18, 0.00],
  [0.00, 1.32, 1.54, 1.60,  1.62, 1.49, 1.17, 0.58, 0.47, 0.42, 0.24],
  [0.00, 1.44, 1.66, 1.72, 1.74, 1.61, 1.31, 0.79, 0.70, 0.66, 0.48],
  [0.00, 1.56, 1.78, 1.84, 1.86, 1.74, 1.46, 1.01, 0.93, 0.90, 0.72],
  [0.00, 1.70, 1.92, 1.98, 2.00, 1.88, 1.61, 1.22, 1.16, 1.14, 0.96],
  [0.00, 1.82, 2.04, 2.10, 2.12, 2.00, 1.76, 1.44, 1.39, 1.38, 1.20],
  [0.00, 2.00, 2.22, 2.28, 2.30, 2.19, 1.98, 1.75, 1.73, 1.74, 1.56],
  [0.00, 2.24, 2.46, 2.52, 2.54, 2.44, 2.26, 2.18, 2.19, 2.22, 2.04]
]) * 51.75

# 5b4 FROM PIP s428 

rpm_levels_5b = np.array([
  72.00000,       82.00000,       84.00000,       85.00000,
  87.00000,       89.00000,       92.00000,       96.00000,
  97.00000,       98.00000,       101.0000
]) * 51.75

n1_trim_levels_5b = np.array([
  [0.00,           0.16,           0.38,           0.46,
    0.46,           0.32,          -0.08,          -1.00,
  -1.14,          -1.28,          -1.24],

  [0.00,
    0.28,           0.50,           0.58,           0.58,
    0.45,           0.07,          -0.78,          -0.90,
  -1.04,          -1.00],

  [0.00,           0.40,
    0.62,           0.70,           0.70,           0.57,
    0.21,          -0.57,          -0.67,          -0.80,
  -0.76],

  [0.00,           0.52,           0.74,
    0.82,           0.82,           0.70,           0.36,
  -0.35,          -0.43,          -0.56,          -0.52,],

  [0.00,           0.66,           0.88,           0.96,
    0.96,           0.84,           0.51,          -0.14,
  -0.20,          -0.32,          -0.28],

  [0.00,
    0.78,           1.00,           1.08,           1.08,
    0.96,           0.66,           0.08,           0.04,
  -0.08,          -0.04],

  [0.00,           0.96,
    1.18,           1.26,           1.26,           1.15,
    0.88,           0.39,           0.39,           0.28,
    0.32],
    
    [0.00,           1.20,           1.42,
    1.50,           1.50,           1.40,           1.16,
    0.82,           0.86,           0.76,           0.80],
]) * 51.75

# FROM PIP s495

rpm_levels_7b = [4000, 4493, 4587, 4757, 4880, 5000, 5081, 5400]

n1_trim_levels_7b = np.array([
  [0,   0,    0,    0,    0,    0,    0,    0],
  [0,  10.6, 10.6, 10.6, 11.6, 13.6, 15.6, 15.6],
  [0,  16.9, 16.9, 16.9, 18.9, 21.9, 26.9, 26.9],
  [0,  22.4, 22.4, 22.4, 25.4, 30.4, 37.4, 37.4],
  [0,  27.7, 28.7, 28.7, 32.7, 39.7, 47.7, 47.7],
  [0,  33.3, 34.3, 35.3, 39.3, 47.3, 56.3, 56.3],
  [0,  38.6, 40.6, 40.6, 45.6, 55.6, 66.6, 66.6],
  [0,  45.9, 46.9, 46.9, 52.9, 63.6, 75.9, 75.9]
])

def apply_n1_trim(n1: np.ndarray, n1mod: int, eng_model='7b'):
  """
  Apply N1 trim to (uncorrected) N1 values (RPM)
  """
  if n1mod < 1 or n1mod > len(n1_trim_levels_7b):
    return n1

  n1_trim_levels = n1_trim_levels_5b if eng_model == '5b' else n1_trim_levels_7b
  rpm_levels = rpm_levels_5b if eng_model == '5b' else rpm_levels_7b

  n1rpm = n1

  trim = n1_trim_levels[n1mod]

  def transform(n1rpm: int):
    closest_i = bisect.bisect_right(rpm_levels, n1rpm)
    
    if closest_i == 0:
      return 0
    if closest_i == len(rpm_levels):
      return trim[-1]

    x0 = rpm_levels[closest_i - 1]
    x1 = rpm_levels[closest_i]

    y0 = trim[closest_i - 1]
    y1 = trim[closest_i]

    k = (y0 - y1) / (x0 - x1)
    y = k * (n1rpm - x0) + y0

    return y 

  n1transform = np.vectorize(transform)  

  return n1rpm - n1transform(n1rpm)


# reverse n1 trim 
def untrim(n1: np.ndarray, n1mod: int, eng_model='7b'):
  """
  Apply N1 trim to (uncorrected) N1 values (RPM)
  """
  if n1mod < 1 or n1mod > len(n1_trim_levels_7b):
    return n1
  
  n1_trim_levels = n1_trim_levels_5b if eng_model == '5b' else n1_trim_levels_7b
  rpm_levels = rpm_levels_5b if eng_model == '5b' else rpm_levels_7b

  n1rpm = n1
  
  trim = n1_trim_levels[n1mod]

  def transform(n1rpm: int):
    closest_i = bisect.bisect_right(rpm_levels, n1rpm)
    if closest_i == 0:
      return 0
    if closest_i == len(rpm_levels):
      return trim[-1]
    return np.interp(n1rpm, rpm_levels, trim)

  n1transform = np.vectorize(transform)  

  return n1rpm + n1transform(n1rpm)

# FROM PIP s572
egt_trim_levels_7b = [0.0, 3.1, 5.3, 7.4, 9.4, 11.1, 13.1, 14.9]

# FROM PIP s379
egt_trim_levels_5b = [0, 1.3, 2.6, 3.9, 5.2, 6.5, 8.6, 11.]

def apply_egt_trim(egt: np.ndarray, n1mod: int, eng_model='7b'):
  """
  Apply N1 trim to (uncorrected) EGT values (degrees Celsium)
  """
  egt_trim_levels = egt_trim_levels_5b if eng_model == '5b' else egt_trim_levels_7b
  return egt - egt_trim_levels[n1mod]

def get_n1_mod_by_position(aircraft_id, engine_pos, n1_mod_config):
  """
  Find n1 modifier in config for specific aircraft id and engine position
  """
  res = n1_mod_config.query('aircraft_id == @aircraft_id and engine_position == @engine_pos')
  if res.shape[0] == 0:
    return 0
  return res.iloc[0].n1_modifier

def get_n1_mod_by_engine_id(engine_id, n1_mod_config):
  """
  Find n1 modifier in config for specific aircraft id and engine position
  """
  res = n1_mod_config.query('engine_id == @engine_id')
  if res.shape[0] == 0:
    return 0
  return res.iloc[0].n1_modifier
