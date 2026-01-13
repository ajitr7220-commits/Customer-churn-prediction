from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

class TrainPipeline:
    def run_pipeline(self):
        ingestion = DataIngestion()
        train_path, test_path = ingestion.initiate_data_ingestion()

        transformation = DataTransformation()
        x_train, x_test, y_train, y_test = transformation.initiate_data_transformation(train_path, test_path)
    

        trainer = ModelTrainer()
        score = trainer.initiate_model_trainer(
            x_train, x_test, y_train, y_test
        )

        print(f"ROC-AUC score: {score}")

if __name__ == "__main__":
    TrainPipeline().run_pipeline()

        
        


