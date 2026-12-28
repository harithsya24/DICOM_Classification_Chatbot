# Lung Nodule CT Classification Prototype

A learning project that connects a 3D CNN for lung CT patches to a FastAPI backend and a Streamlit chat interface.

> **Not for medical use.** The recorded model performs no better than chance. Do not use this project for screening, diagnosis or any clinical decision.

## Status

- The trained model file is **not included**. Without it, the API returns `503 Model not available` and makes no prediction.
- The interface, file handling and training notebook are here to read and build on.

## Recorded result

The training notebook reports this for a balanced test set of 242 samples:

| Metric | Value |
|---|---|
| Accuracy | 50.4% |
| AUC | 0.504 |
| Recall, positive class | 100% |
| Recall, negative class | 0% |

The model predicted the positive class for every sample. The notebook also tries hyperparameter tuning, but its final test output was not saved, so no improved result is claimed.

## Known limitations

- **Labels:** LUNA16 candidate labels mark nodule vs. non-nodule, not malignant vs. benign. The app's "Benign" and "Malignant" labels are therefore not supported by the training data.
- **Loss function:** the first focal loss in the notebook has no term for negative samples, which may explain why the model predicts only one class.
- **Input:** the app takes a 64x64x64 crop from the center of the volume. It does not find nodules.
- **Reproducibility:** the attention model used in the notebook's evaluation is not defined in the saved notebook.

## Structure

| Path | Contents |
|---|---|
| `main.py` | FastAPI backend |
| `app.py` | Streamlit interface |
| `components/` | Chat and interface components |
| `utils/data_processor.py` | DICOM and NIfTI loading and preprocessing |
| `notebooks/Classifier_Training.ipynb` | Data preparation, training and evaluation |

## Run locally

```bash
git clone https://github.com/harithsya24/DICOM_Classification_Chatbot.git
cd DICOM_Classification_Chatbot
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set `API_BASE_URL` in `config.py` to `http://localhost:8000`. **By default it points to a hosted server, so uploaded files leave your computer.** Then start both parts in separate terminals:

```bash
python run_api.py
streamlit run app.py
```

To use your own model, save it as `models/nodule_classifier_resnet_attention.h5`. If it uses custom layers, pass their real implementations to `load_model` in `main.py`.

The chat can use a Hugging Face model. Set `HUGGINGFACE_API_KEY` in a `.env` file if you need one. Chat messages may be sent to Hugging Face.

## Privacy

Do not upload real patient data.
