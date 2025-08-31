import requests

review = {"text": "J'adore ce produit"}
r = requests.post("http://127.0.0.1:8000/predict", json=review)
print(r.json())
