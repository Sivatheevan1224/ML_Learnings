import sys
import os

# Add the workspace root to sys.path so we can import src modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.exception import CustomException
from src.logger import logging
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

class TrainPipeline:
    def run_pipeline(self):
        try:
            logging.info("--- Beginning automated end-to-end model training execution run ---")
            ingestion = DataIngestion()
            train_path, val_path, test_path = ingestion.initiate_train_val_test_data_ingestion()
            
            transformation = DataTransformation()
            (train_log, val_log, test_log,
             train_tree, val_tree, test_tree, _, _) = transformation.initiate_data_transformation(train_path, val_path, test_path)
            
            trainer = ModelTrainer()
            pr_auc_score = trainer.initiate_model_trainer(train_log, val_log, test_log, train_tree, val_tree, test_tree)
            
            logging.info(f"--- Pipeline run completed successfully. Performance PR-AUC metric score achieved: {pr_auc_score:.4f} ---")
            print(f"Pipeline executed successfully. Metric PR-AUC: {pr_auc_score:.4f}")
        except Exception as e:
            logging.error("Automated training pipeline execution failed.")
            raise CustomException(e, sys)

if __name__ == "__main__":
    pipeline = TrainPipeline()
    pipeline.run_pipeline()
