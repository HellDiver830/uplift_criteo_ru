
import pandas as pd

def read_dataset(path: str) -> pd.DataFrame:
    """
    Read CSV with columns:
    - treatment: {0,1}
    - conversion (or 'visit'): {0,1} - target
    - x1..xN - features
    """
    df = pd.read_csv(path, low_memory=False)
    return df
