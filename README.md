# Exoplanet Classification Suite

A Streamlit application for exploring exoplanet classification. The app's source includes file-upload paths for K2, TESS, and Kepler data, training and evaluating several classifiers, batch prediction, model tuning, and saving/loading model artifacts. It also embeds a chatbot view from `streamlit_chatbot_app.py`.

This README describes the checked-in source structure. It does not claim that the models are scientifically validated or that the displayed metrics have been independently reproduced.

## Run locally

The repository contains a `requirements.txt` but does not include a raw training dataset. Install dependencies in a virtual environment, then launch the Streamlit app:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The requirements include TensorFlow and sentence-transformers, so installation can be large and may depend on the Python version and platform. Check the upstream package compatibility if installation fails. Use the app's upload controls for the required catalogue files; check the expected columns in the source before preparing data.

## What is in the repository

- `app.py`: main Streamlit UI, classifier workflows and model handling.
- `streamlit_chatbot_app.py`: chatbot UI imported by the app.
- `vector_db_builder.py`: helper for building the chatbot's vector index.
- `exoplanet_models/`: serialized estimators/scalers, metadata, feature columns, training history and numerous batch-prediction CSVs.
- `requirements.txt`: Python dependencies.

## Architecture

1. The Streamlit UI accepts catalogue files and exposes training, evaluation, prediction and tuning flows.
2. The application prepares features and uses scikit-learn estimators, with optional LightGBM/XGBoost imports in the source.
3. Model/scaler files and metadata are stored under `exoplanet_models/` and loaded for later use.
4. A separate embedded chatbot module is imported into the application; `vector_db_builder.py` is present for its retrieval data.

This is a code-structure summary, not a claim that every optional model path or chatbot workflow is currently configured on every machine.

## Tradeoffs and limitations

- Keeping serialized models makes the demo easier to reopen, but pickle files are tied to Python/library versions and should only be loaded when trusted. Do not load pickle files from unknown sources.
- The repository contains many generated prediction CSVs and model artifacts but no raw training catalog. A reviewer therefore cannot reproduce training from the repository alone without supplying compatible data.
- A model comparison UI is useful for experimentation, but it does not by itself establish a reliable generalization result. Record the dataset, split strategy, leakage checks and evaluation protocol before presenting metrics as evidence.
- Several large ML dependencies increase setup time. Optional model families may require additional platform-specific configuration.

## Data and responsible use

Use properly licensed, documented catalogue data. Keep source data, credentials and private records out of commits. Before publishing results, document the label definition, data source, preprocessing, train/test split and limitations. Predictions are exploratory and should not be presented as confirmed exoplanet discoveries.
