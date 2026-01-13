import pandas as pd
from sklearn.model_selection import train_test_split
import os

class DataIngestion:
    def __init__(self):
        self.source_path = "data/Churn.csv"
        self.raw_path = "artifacts/raw.csv"
        self.train_path = "artifacts/train.csv"
        self.test_path = "artifacts/test.csv"

    def initiate_data_ingestion(self):
            df = pd.read_csv(self.source_path)
            df = df.drop(columns=["customerID"])

            os.makedirs("data", exist_ok=True)
            

            df.to_csv(self.raw_path, index=False)

            train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

            train_df.to_csv(self.train_path, index=False)
            test_df.to_csv(self.test_path, index=False)

            return self.train_path, self.test_path
    
if __name__ == "__main__":
     obj = DataIngestion()
     train_path, test_path = obj.initiate_data_ingestion()
     print("Data ingestion completed")
     
     
     
            


        