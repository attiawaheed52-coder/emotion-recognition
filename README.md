# Emotion Recognition from Text

Type an English sentence and the app predicts one of six emotions (joy, love, surprise, fear, sadness, anger) with a confidence score and the score for every emotion.

![Screenshot placeholder](docs/screenshot.png)

## Architecture

```
React (Vite)  --POST /predict-->  FastAPI  -->  clean text -> encode -> ANN  -->  emotion + scores
  :5173                            :8000          preprocess.py        model/
```

ANN: Embedding(64) -> GlobalAveragePooling1D -> Dense(64, relu) -> Dropout(0.5) -> Dense(6, softmax)

## Project structure

```
backend/    preprocess.py  train.py  predict.py  app.py  tests/  data/  model/
frontend/   Vite + React app (src/App.jsx, src/App.css)
```

## 1. Get the dataset

Download the Kaggle dataset "Emotions dataset for NLP" and put `train.txt`, `val.txt` and `test.txt` in `backend/data/`. Each line is `text;emotion`.

## 2. Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python train.py                   # trains and saves files in model/
uvicorn app:app --reload          # API on http://localhost:8000
```

Training prints the test accuracy, classification report and confusion matrix, and saves them in `model/metrics.json`. Report your own measured result here after training: **Test accuracy: _run train.py to measure_**.

Run the tests (they do not need a trained model):

```bash
pip install -r requirements-dev.txt
pytest
```

### API

```bash
curl http://localhost:8000/health
# {"status":"ok","model_loaded":true}

curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"text": "I got the job, I am so happy!"}'
# {"emotion":"joy","confidence":0.91,"scores":{"anger":0.01,"fear":0.02,"joy":0.91,...}}
```

Errors return `{"detail": "..."}`: 422 for empty text, text over 500 characters or a sentence with no recognizable words, and 503 if the model has not been trained yet.

Settings (environment variables): `EMOTION_MODEL_DIR` for the model folder and `CORS_ORIGINS` for allowed frontend addresses (comma separated).

## 3. Frontend

```bash
cd frontend
cp .env.example .env              # set VITE_API_URL if your API is elsewhere
npm install
npm run dev                       # http://localhost:5173
```

## Future improvements

GloVe embeddings, an LSTM comparison, class weights for rare emotions, and a transformer such as DistilBERT.
