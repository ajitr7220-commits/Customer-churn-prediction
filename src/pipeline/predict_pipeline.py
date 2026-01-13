import pandas as pd
from src.utils import load_object

class predictPipeline:
    def __init__(self):
        self.preprocessor_path = "artifacts/preprocessor.pkl"
        self.model_path = "artifacts/model.pkl"

    def predict(self, features: dict):
        try:

            df = pd.DataFrame([features])
            preprocessor = load_object(self.preprocessor_path)
            model = load_object(self.model_path)

            if preprocessor is None or model is None:
                raise ValueError("model or preprocessor not loaded")
            
            data_transformed = preprocessor.transform(df)
            prediction = model.predict_proba(data_transformed)[0][1]

            return round(float(prediction), 2)
        
        except Exception as e:
            raise Exception(f"prediction failed: {e}")
    

    


    
