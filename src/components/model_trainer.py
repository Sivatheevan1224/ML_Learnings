import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dataclasses import dataclass
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from src.exception import CustomException
from src.logger import logging
from src.utils import evaluate_models, save_object


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("Credit_Card_Fraud_Detection_Experimentation")

    def initiate_model_trainer(self, train_log_arr, val_log_arr, test_log_arr, train_tree_arr, val_tree_arr, test_tree_arr):
        try:
            logging.info("Splitting transformed data matrix structures into isolated feature and target vectors.")
            X_train_log, y_train_log = train_log_arr[:, :-1], train_log_arr[:, -1]
            X_val_log, y_val_log = val_log_arr[:, :-1], val_log_arr[:, -1]
            X_test_log, y_test_log = test_log_arr[:, :-1], test_log_arr[:, -1]
            
            X_train_tree, y_train_tree = train_tree_arr[:, :-1], train_tree_arr[:, -1]
            X_val_tree, y_val_tree = val_tree_arr[:, :-1], val_tree_arr[:, -1]
            X_test_tree, y_test_tree = test_tree_arr[:, :-1], test_tree_arr[:, -1]
            
            log_models = {
                "Logistic_Regression": LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
            }
            tree_models = {
                "Random_Forest_Classifier": RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
            }
            
            logging.info("Evaluating model candidates across their specific preprocessing pipelines.")
            log_reports = evaluate_models(X_train_log, y_train_log, X_val_log, y_val_log, log_models)
            tree_reports = evaluate_models(X_train_tree, y_train_tree, X_val_tree, y_val_tree, tree_models)
            
            combined_reports = {**log_reports, **tree_reports}
            
            best_model_name = max(combined_reports, key=lambda k: combined_reports[k]["PR_AUC"])
            best_model_metadata = combined_reports[best_model_name]
            best_model_obj = best_model_metadata["trained_model_object"]
            
            logging.info(
                f"Top performing model selected: [{best_model_name}] "
                f"F1: {best_model_metadata['F1_Score']:.4f} | "
                f"PR-AUC: {best_model_metadata['PR_AUC']:.4f}"
            )
            
            is_tree = "Forest" in best_model_name
            X_test_final = X_test_tree if is_tree else X_test_log
            y_test_final = y_test_tree if is_tree else y_test_log
            
            with mlflow.start_run(run_name=best_model_name):
                if hasattr(best_model_obj, "get_params"):
                    mlflow.log_params(best_model_obj.get_params())
                
                test_preds = best_model_obj.predict(X_test_final)
                mlflow.log_metric("Test_F1_Score", float(f1_score(y_test_final, test_preds, zero_division=0)))
                mlflow.log_metric("Validation_PR_AUC", best_model_metadata["PR_AUC"])
                mlflow.log_metric("Validation_Precision", best_model_metadata["Precision"])
                mlflow.log_metric("Validation_Recall", best_model_metadata["Recall"])
                
                mlflow.sklearn.log_model(
                    sk_model=best_model_obj, 
                    name="model",
                    registered_model_name="Production_Fraud_Detection_Classifier"
                )
                
                save_object(
                    file_path=self.model_trainer_config.trained_model_file_path,
                    obj=best_model_obj
                )
                
            return best_model_metadata["PR_AUC"]
            
        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    from src.components.data_transformation import DataTransformation
    try:
        train_path = "artifacts/train.csv"
        val_path = "artifacts/val.csv"
        test_path = "artifacts/test.csv"
        
        data_trans = DataTransformation()
        (
            train_log_arr,
            val_log_arr,
            test_log_arr,
            train_tree_arr,
            val_tree_arr,
            test_tree_arr,
            _,
            _
        ) = data_trans.initiate_data_transformation(train_path, val_path, test_path)
        
        trainer = ModelTrainer()
        pr_auc = trainer.initiate_model_trainer(
            train_log_arr,
            val_log_arr,
            test_log_arr,
            train_tree_arr,
            val_tree_arr,
            test_tree_arr
        )
        print(f"Model training completed successfully. Best Model PR-AUC: {pr_auc}")
    except Exception as e:
        raise CustomException(e, sys)