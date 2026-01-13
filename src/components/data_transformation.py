import os
import sys
import pandas as pd
from dataclasses import dataclass
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn. impute import SimpleImputer
from ..utils import save_object

class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join("artifacts", "preprocessor.pkl")

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()


    def get_data_transformation_object(self, x_train):

        numerical_columns = x_train.select_dtypes(include=["int64","float64"]).columns.tolist()
        categorical_columns = x_train.select_dtypes(include=["object"]).columns.tolist()


        num_pipeline = Pipeline(
                steps=[
                    ("imputer",
                     SimpleImputer(strategy="median")),
                     ("scaler",
                      StandardScaler()),
                ]
            )

        cat_pipeline = Pipeline(
                steps=[
                    ("imputer",
                     SimpleImputer(strategy="most_frequent")),
                     ("onehot",
                      OneHotEncoder(handle_unknown="ignore")),
                ]
            )
        

        preprocessor = ColumnTransformer(
            [
                    ("num_pipeline",
                     num_pipeline, numerical_columns),
                     ("cat_pipeline",
                      cat_pipeline, categorical_columns),
                     
                ]
            )
        
        

        return preprocessor
    
        
    def initiate_data_transformation(self, train_path, test_path):
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            target_column ="Churn"

            x_train = train_df.drop(columns=[target_column])
            y_train = train_df[target_column]

            x_test = test_df.drop(columns=[target_column])
            y_test = test_df[target_column]

            y_train = y_train.map({"No": 0, "Yes": 1})
            y_test = y_test.map({"No": 0, "Yes": 1})

            preprocessor = self.get_data_transformation_object(x_train)

            x_train_transformed = preprocessor.fit_transform(x_train)
            x_test_transformation = preprocessor.transform(x_test)

            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessor,
            )
            print("preprocessor saved at artifacts/preprocessor.pkl")
            return(
                x_train_transformed,
                x_test_transformation,
                y_train,
                y_test,
            )
    
        



        
            
        






