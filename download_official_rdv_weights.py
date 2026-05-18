import urllib.request
from pathlib import Path


WEIGHTS_DIR = Path(r"E:\project\SurgeNet_Project\weights")
BASE_URL = "https://s3.unistra.fr/camma_public/github/rendezvous"

FILES = [
    "rendezvous_l8_cholect50_crossval_k1_layernorm_lowres.pth",
    "rendezvous_l8_cholect50_crossval_k2_layernorm_lowres.pth",
    "rendezvous_l8_cholect50_crossval_k3_layernorm_lowres.pth",
    "rendezvous_l8_cholect50_crossval_k4_layernorm_lowres.pth",
    "rendezvous_l8_cholect50_crossval_k5_layernorm_lowres.pth",
]


def download(name):
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    path = WEIGHTS_DIR / name
    if path.exists() and path.stat().st_size > 1_000_000:
        print(f"EXISTS {name} {path.stat().st_size}")
        return
    url = f"{BASE_URL}/{name}"
    print(f"DOWNLOADING {url}")
    tmp = path.with_suffix(path.suffix + ".tmp")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)
    print(f"SAVED {name} {path.stat().st_size}")


def main():
    for name in FILES:
        download(name)


if __name__ == "__main__":
    main()
