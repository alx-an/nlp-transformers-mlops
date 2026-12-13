"""Проверка работающего сервиса и совпадения с прогнозами из лабораторной №2."""
from math import isclose

import requests

from client import REVIEWS, URL


def check():
    with requests.Session() as session:
        health = session.get(URL + "/health", timeout=10)
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "model_loaded": True}
        for path in ("/docs", "/openapi.json", "/static/swagger-ui-bundle.js"):
            assert session.get(URL + path, timeout=10).status_code == 200
        for text, expected in zip(REVIEWS, [0.315874, 0.588844, 0.600365]):
            r = session.post(URL + "/predict", json={"text": text}, timeout=10)
            assert r.status_code == 200
            out = r.json()
            assert isclose(out["p_positive"], expected, abs_tol=1e-5)
            assert isclose(out["confidence"], max(expected, 1 - expected), abs_tol=1e-5)
            assert out["label"] == ("positive" if expected > 0.5 else "negative")
            assert out["inference_ms"] >= 0
            print(r.status_code, out["label"], out["p_positive"])
        cases = [{}, {"text": ""}, {"text": "   "}, {"text": None},
                 {"text": 123}, {"text": "x" * 2001}, {"text": "ok", "extra": 0}]
        for body in cases:
            r = session.post(URL + "/predict", json=body, timeout=10)
            assert r.status_code == 422
            print(r.status_code, r.json()["detail"][0]["type"])
        r = session.post(URL + "/predict", json={"text": "x" * 2000}, timeout=10)
        assert r.status_code == 200
        print("All checks passed")


if __name__ == "__main__":
    check()
