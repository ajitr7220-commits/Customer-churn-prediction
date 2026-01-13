from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from src.utils import save_object

class ModelTrainer:
    def __init__(self):
        self.model_path = "artifacts/model.pkl"

    def initiate_model_trainer(self, x_train, x_test, y_train, y_test):
        model = XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            random_state=42,
            eval_metric="logloss"

        )

        model.fit(x_train, y_train)

        preds = model.predict_proba(x_test)[:, 1]
        score = roc_auc_score(y_test, preds)

        save_object(self.model_path, model)

        return score
    



