"""Downloads the NYT Connections puzzle dataset.

How it works:
    1. Downloads Connections_Data.csv from the eric27n/NYT-Connections dataset on HuggingFace:
       https://huggingface.co/datasets/eric27n/NYT-Connections
    2. Saves it to src/data/raw/connections.csv.
    3. If the file is already there, it does nothing, so everyone on the team uses the same copy.

The CSV has one row per word (16 rows per puzzle), with the puzzle date, the word,
its group name, its difficulty level (0 = yellow to 3 = purple) and its board position.

Run from the project folder:
    py src/data/download_data.py
"""

import os
import urllib.request

URL = "https://huggingface.co/datasets/eric27n/NYT-Connections/resolve/main/Connections_Data.csv"
RAW_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "connections.csv")


def download_dataset(url=URL, path=RAW_PATH):
    # Keep the existing file so everyone on the team uses the same copy
    if os.path.exists(path):
        print("Dataset already downloaded:", os.path.normpath(path))
        return

    os.makedirs(os.path.dirname(path), exist_ok=True)
    print("Downloading", url)
    urllib.request.urlretrieve(url, path)
    print("Saved to", os.path.normpath(path))


if __name__ == "__main__":
    download_dataset()
