# 🌦️ Jena Climate — Prévision de la température

Application Streamlit qui compare plusieurs réseaux de neurones (neurone simple, réseau dense, CNN 1D, RNN, LSTM, GRU) pour prévoir la température à Jena une heure après les cinq derniers jours d'observations.

## Lancement local

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Application en ligne : https://jena-climate-cnn.streamlit.app

## Déploiement sur Streamlit Community Cloud

1. Pousser `streamlit_app.py` et `requirements.txt` dans le dépôt.
2. Cliquer sur **Reboot** dans Streamlit Cloud.

L'entraînement des six réseaux peut prendre plusieurs minutes.
