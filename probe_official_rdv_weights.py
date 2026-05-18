from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


BASE = "https://s3.unistra.fr/camma_public/github/rendezvous"

CANDIDATES = [
    "rendezvous_l8_cholect50_batchnorm_highres.pth",
    "rendezvous_l8_cholect50_layernorm_highres.pth",
    "rendezvous_l8_cholect50_rdv_batchnorm_highres.pth",
    "rendezvous_l8_cholect50_rdv_layernorm_highres.pth",
    "rendezvous_l8_cholect50_highres.pth",
    "rendezvous_l8_cholect50_rdv_highres.pth",
    "rendezvous_l8_cholect50_batchnorm_lowres.pth",
    "rendezvous_l8_cholect50_challenge_k0_batchnorm_lowres.pth",
    "rendezvous_l8_cholect50_challenge_k0_batchnorm_highres.pth",
    "rendezvous_l8_cholect50_challenge_k0_layernorm_highres.pth",
    "rendezvous_l8_cholect50_tf1_highres.zip",
    "rendezvous_l8_cholect50_tensorflow1_highres.zip",
    "rendezvous_l8_cholect50_tensorflow_v1_highres.zip",
    "rendezvous_l8_cholect50_highres_tf1.zip",
    "rendezvous_l8_cholect50_highres_tensorflow_v1.zip",
    "rdv_l8_cholect50_highres_tf1.zip",
    "rdv_l8_cholect50_tensorflow_v1_highres.zip",
    "rendezvous_l8_cholect50_tf2_highres.zip",
    "rendezvous_l8_cholect50_tensorflow2_highres.zip",
    "rendezvous_l8_cholect50_tensorflow_v2_highres.zip",
]


def probe(name):
    url = f"{BASE}/{name}"
    req = Request(url, method="HEAD")
    try:
        with urlopen(req, timeout=20) as response:
            size = response.headers.get("Content-Length", "?")
            print(f"FOUND {size:>12} {url}")
    except HTTPError as exc:
        print(f"MISS  HTTP {exc.code:>3} {url}")
    except URLError as exc:
        print(f"ERROR {exc.reason} {url}")


def main():
    for name in CANDIDATES:
        probe(name)


if __name__ == "__main__":
    main()
