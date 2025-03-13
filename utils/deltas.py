import pandas as pd 
import numpy as np 
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from .utils import * 
from .training import * 
from collections.abc import Callable

def train_engine_baseline(points: pd.DataFrame, x_param='n1a_peak_k', y_param='egt_peak_k', degree=1):
  model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
  model.fit(points[[x_param]], points[y_param])
  return model

def compute_egtm(
    points: pd.DataFrame, 
    model: LinearRegression, 
    x_param='n1a_peak_k', 
    y_param='egt_peak_k', 
    egt_limit=35
):
  delta = model.predict(points[[x_param]]) - points[y_param]
  return delta + egt_limit

def calculate_egtm_from_baseline(
    baseline: Callable, 
    x_values: np.ndarray, 
    y_values: np.ndarray, 
    egt_limit=35,
    alpha=1.0
):
  delta = baseline(x_values) - y_values
  return alpha * delta + egt_limit


