"""Загрузка официальных разбиений Rotten Tomatoes в формате Parquet."""
from pathlib import Path
from urllib.request import urlopen

BASE = ("https://huggingface.co/datasets/cornell-movie-review-data/"
        "rotten_tomatoes/resolve/refs%2Fconvert%2Fparquet/default")
folder = Path(__file__).parent / "reviews"
folder.mkdir(exist_ok=True)
for part in ("train", "validation", "test"):
    target = folder / f"{part}.parquet"
    if not target.exists():
        with urlopen(f"{BASE}/{part}/0000.parquet", timeout=90) as response:
            data = response.read()
        if not (data.startswith(b"PAR1") and data.endswith(b"PAR1")):
            raise ValueError(f"Invalid parquet file: {part}")
        target.write_bytes(data)
    print(part, target.stat().st_size)
