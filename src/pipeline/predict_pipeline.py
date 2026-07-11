import sys
import os
import pandas as pd

# Add the workspace root to sys.path so we can import src modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.exception import CustomException
from src.logger import logging
from src.utils import load_object

class PredictPipeline:
    def __init__(self):
        pass
        
    def predict(self, features):
        try:
            model_path = os.path.join("artifacts", "model.pkl")
            model = load_object(file_path=model_path)
            model_class_name = model.__class__.__name__
            is_tree = "Forest" in model_class_name or "Tree" in model_class_name
            preprocessor_file = "preprocessor_tree.pkl" if is_tree else "preprocessor_log.pkl"
            preprocessor_path = os.path.join("artifacts", preprocessor_file)
            logging.info(f"Inference engine loading preprocessor configuration selection: {preprocessor_file}")
            preprocessor = load_object(file_path=preprocessor_path)
            scaled_data = preprocessor.transform(features)
            preds = model.predict(scaled_data)
            return preds
        except Exception as e:
            raise CustomException(e, sys)

class CustomData:
    def __init__(self, V1: float, V2: float, V3: float, V4: float, V5: float, Amount: float):
        self.V1 = V1
        self.V2 = V2
        self.V3 = V3
        self.V4 = V4
        self.V5 = V5
        self.Amount = Amount
        
    def get_data_as_data_frame(self):
        try:
            custom_data_input_dict = {
                "V1": [self.V1], "V2": [self.V2], "V3": [self.V3], "V4": [self.V4], "V5": [self.V5],
                "V6": [0.0], "V7": [0.0], "V8": [0.0], "V9": [0.0], "V10": [0.0],
                "V11": [0.0], "V12": [0.0], "V13": [0.0], "V14": [0.0], "V15": [0.0],
                "V16": [0.0], "V17": [0.0], "V18": [0.0], "V19": [0.0], "V20": [0.0],
                "V21": [0.0], "V22": [0.0], "V23": [0.0], "V24": [0.0], "V25": [0.0],
                "V26": [0.0], "V27": [0.0], "V28": [0.0], "Amount": [self.Amount]
            }
            return pd.DataFrame(custom_data_input_dict)
        except Exception as e:
            raise CustomException(e, sys)
