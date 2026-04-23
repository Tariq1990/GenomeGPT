import numpy as np
from sklearn.metrics import mean_squared_error, f1_score

def calculate_rmse(y_true, y_pred):
    """
    Calculate Root Mean Squared Error.
    """
    return np.sqrt(mean_squared_error(y_true, y_pred))

def calculate_f1(y_true, y_pred):
    """
    Calculate F1 Score.
    """
    return f1_score(y_true, y_pred, average='weighted')

def custom_error_function(y_true, y_pred, alpha=0.1):
    """
    Custom error function as defined in the proposal.
    
    Args:
        y_true: Ground truth values.
        y_pred: Predicted values.
        alpha: Weighting parameter.
    """
    # Placeholder for custom logic
    diff = np.abs(np.array(y_true) - np.array(y_pred))
    return np.mean(diff * alpha)
