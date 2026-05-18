"""
Deprecated debugging entrypoint.

Do not use this script for CholecT50 reproduction. The SurgeNet ViT/CaFormer
checkpoint in this project is a self-supervised backbone and does not include a
trained 100-class CholecT50 triplet head.

Use validate_cholect50.py instead.
"""

from validate_cholect50 import main


if __name__ == "__main__":
    print("NOTE: test_inference.py is deprecated; forwarding to validate_cholect50.py")
    main()
