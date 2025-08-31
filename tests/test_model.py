import joblib

def test_model_loads():
    model = joblib.load("model/sentiment_model.pkl")
    assert model is not None
