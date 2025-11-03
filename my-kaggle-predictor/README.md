# Bangladesh Power Demand – 24h Forecast (Streamlit)

Free, public Streamlit app that serves a Kaggle-trained hybrid model (Ridge baseline + TCN/GRU/Attention).

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

Make sure you have a checkpoint in `outputs/dynamic/` (e.g., `hybrid_v35_online_2025-07-31.pt`).

## Deploy on Streamlit Community Cloud
1. Push this folder to a **public GitHub repo**.
2. Go to Streamlit Community Cloud → New app → select repo → file = `app.py`.
3. Ensure the Google Sheets in `model_core.py` are publicly viewable.
