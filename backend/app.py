"""FastAPI server: POST /predict, GET /health."""
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

import predict

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
log = logging.getLogger('emotion-api')

MAX_CHARS = 500
ORIGINS = os.environ.get('CORS_ORIGINS', 'http://localhost:5173,http://localhost:3000').split(',')
# Any *.vercel.app site may call this public demo API, so a Vercel frontend works without extra setup
ORIGIN_REGEX = os.environ.get('CORS_ORIGIN_REGEX', r'https://.*\.vercel\.app')


class TextIn(BaseModel):
    text: str

    @field_validator('text')
    @classmethod
    def check_text(cls, value):
        value = value.strip()
        if not value:
            raise ValueError('Text must not be empty.')
        if len(value) > MAX_CHARS:
            raise ValueError(f'Text must be at most {MAX_CHARS} characters.')
        return value


def get_predictor(app):
    """Return the loaded model, loading it on first use (also works on serverless hosts)."""
    if app.state.predictor is None:
        try:
            app.state.predictor = predict.load_predictor()
            log.info('Model loaded (%s).', type(app.state.predictor).__name__)
        except Exception:
            log.exception('Model could not be loaded. Run train.py and export_weights.py first.')
    return app.state.predictor


@asynccontextmanager
async def lifespan(app):
    """Try to load the model once at startup."""
    app.state.predictor = None
    get_predictor(app)
    yield


app = FastAPI(title='Emotion Recognition API', lifespan=lifespan)
app.state.predictor = None  # set before startup so serverless hosts without lifespan still work
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_origin_regex=ORIGIN_REGEX,
                   allow_methods=['*'], allow_headers=['*'])


@app.exception_handler(RequestValidationError)
async def on_invalid(request: Request, exc: RequestValidationError):
    message = exc.errors()[0].get('msg', 'Invalid request.').removeprefix('Value error, ')
    return JSONResponse(status_code=422, content={'detail': message})


@app.get('/')
def root():
    """Landing info, so opening the API address in a browser shows something useful."""
    return {'name': 'Emotion Recognition API', 'docs': '/docs', 'health': '/health',
            'predict': 'POST /predict with {"text": "..."}'}


@app.get('/health')
def health(request: Request):
    return {'status': 'ok', 'model_loaded': get_predictor(request.app) is not None}


@app.post('/predict')
def predict_text(body: TextIn, request: Request):
    predictor = get_predictor(request.app)
    if predictor is None:
        raise HTTPException(503, 'Model is not loaded. Train it first with: python train.py')
    try:
        result = predictor.predict(body.text)
    except ValueError as err:
        raise HTTPException(422, str(err))
    log.info('Predicted %s (%.2f)', result['emotion'], result['confidence'])
    return result
