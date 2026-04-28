import os
import urllib.request

url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
path = "data/input.txt"

os.makedirs("data", exist_ok=True)

if not os.path.exists(path):
    print("downloading dataset...")
    urllib.request.urlretrieve(url, path)

print("already done.")