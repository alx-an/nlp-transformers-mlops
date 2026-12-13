"""Запуск после старта контейнера. Первая серия служит прогревом."""
from statistics import mean, median
from time import perf_counter
import requests

URL = "http://127.0.0.1:8000"
REVIEWS = [
    "The jokes fall flat and the story drags.",
    "A tender and surprisingly funny little adventure.",
    "Beautiful images barely hide a painfully dull story.",
]


def main():
    latency, inference = [], []
    with requests.Session() as session:
        health = session.get(URL + "/health", timeout=10)
        health.raise_for_status()
        print(health.json())
        for i in range(33):
            body = {"text": REVIEWS[i % 3]}
            start = perf_counter()
            r = session.post(URL + "/predict", json=body, timeout=10)
            ms = (perf_counter() - start) * 1000
            r.raise_for_status()
            result = r.json()
            if i < 3:
                print(i + 1, r.status_code, result)
            else:
                latency.append(ms)
                inference.append(result["inference_ms"])
    print(f"n={len(latency)}  mean={mean(latency):.3f} ms  "
          f"median={median(latency):.3f} ms")
    print(f"Mean inference={mean(inference):.3f} ms")


if __name__ == "__main__":
    main()
