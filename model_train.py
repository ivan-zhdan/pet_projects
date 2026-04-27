import joblib
import lightgbm as lgb
from preprocessing import preprocess_data


def train_and_save_model(data_path, model_save_path='lgbm_model.pkl'):
    X_train, X_test, y_train, y_test = preprocess_data(data_path)

    model = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=7,
        num_leaves=31,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.early_stopping(stopping_rounds=50)]
    )

    joblib.dump(model, model_save_path)
    joblib.dump(X_train.columns.tolist(), 'model_columns.pkl')


if __name__ == "__main__":
    train_and_save_model('credit_risk_dataset.csv')