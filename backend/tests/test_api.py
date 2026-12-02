import pytest
from fastapi.testclient import TestClient

from app import app


class FakePredictor:
    def predict(self, text):
        if text == 'the':
            raise ValueError('The sentence has no recognizable words. Try a longer sentence.')
        return {'emotion': 'joy', 'confidence': 0.9, 'scores': {'joy': 0.9, 'fear': 0.1}}


@pytest.fixture
def client():
    with TestClient(app) as c:  # startup tolerates a missing model
        c.app.state.predictor = FakePredictor()
        yield c


def test_health(client):
    assert client.get('/health').json() == {'status': 'ok', 'model_loaded': True}


def test_predict_ok(client):
    body = client.post('/predict', json={'text': 'I am so happy'}).json()
    assert body['emotion'] == 'joy' and 'scores' in body


@pytest.mark.parametrize('text, message', [('   ', 'empty'), ('a' * 501, '500')])
def test_predict_validation(client, text, message):
    res = client.post('/predict', json={'text': text})
    assert res.status_code == 422 and message in res.json()['detail']


def test_predict_unrecognizable_sentence(client):
    assert client.post('/predict', json={'text': 'the'}).status_code == 422


def test_predict_without_model(client):
    client.app.state.predictor = None
    assert client.post('/predict', json={'text': 'hi there'}).status_code == 503


def test_root_and_vercel_cors(client):
    assert client.get('/').json()['docs'] == '/docs'
    res = client.get('/health', headers={'Origin': 'https://my-app.vercel.app'})
    assert res.headers['access-control-allow-origin'] == 'https://my-app.vercel.app'
    res = client.get('/health', headers={'Origin': 'https://evil.example.com'})
    assert 'access-control-allow-origin' not in res.headers
