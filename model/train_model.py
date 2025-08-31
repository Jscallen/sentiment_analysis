from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import joblib
from pathlib import Path
import pandas as pd

def main():
    Path("model").mkdir(exist_ok=True)

    # Mini dataset d'exemple
    data = {
        "text": [
            "J'adore ce produit",
            "Ce service est nul",
            "Livraison rapide et efficace",
            "Très mauvais rapport qualité-prix",
            "Satisfait de mon achat",
            "Je ne recommande pas",
            "Excellent service client",
            "Horrible expérience"
        ],
        "label": ["positif", "négatif", "positif", "négatif", "positif", "négatif", "positif", "négatif"]
    }
    df = pd.DataFrame(data)

    X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=0.25, random_state=42)

    pipeline = Pipeline([
        ('vect', CountVectorizer()),
        ('clf', MultinomialNB())
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Accuracy: {acc:.2f}")

    joblib.dump(pipeline, "model/sentiment_model.pkl")
    print("Model saved to model/sentiment_model.pkl")

if __name__ == "__main__":
    main()
