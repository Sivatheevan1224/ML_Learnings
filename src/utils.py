import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dill
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    precision_recall_curve,
    auc
)

from src.exception import CustomException
from src.logger import logging


def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)
        logging.info(f"Successfully serialized asset data object onto file path: {file_path}")
    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    try:
        with open(file_path, "rb") as file_obj:
            return dill.load(file_obj)
    except Exception as e:
        raise CustomException(e, sys)


def evaluate_models(X_train, y_train, X_val, y_val, models: dict) -> dict:
    try:
        report = {}
        for model_name, model in models.items():
            logging.info(f"Beginning operational fit execution phase parameter tuning for: {model_name}")
            model.fit(X_train, y_train)
            val_preds = model.predict(X_val)
            
            if hasattr(model, "predict_proba"):
                val_probs = model.predict_proba(X_val)[:, 1]
                precision, recall, _ = precision_recall_curve(y_val, val_probs)
                pr_auc = auc(recall, precision)
            else:
                pr_auc = 0.0
            
            f1 = f1_score(y_val, val_preds, zero_division=0)
            precision_val = precision_score(y_val, val_preds, zero_division=0)
            recall_val = recall_score(y_val, val_preds, zero_division=0)
            
            report[model_name] = {
                "F1_Score": float(f1),
                "Precision": float(precision_val),
                "Recall": float(recall_val),
                "PR_AUC": float(pr_auc),
                "trained_model_object": model
            }
            logging.info(f"Model evaluation complete -> [{model_name}] F1: {f1:.4f} | PR-AUC: {pr_auc:.4f}")
            
        return report
    except Exception as e:
        raise CustomException(e, sys)