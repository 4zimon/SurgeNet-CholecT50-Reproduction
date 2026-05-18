"""
Compatibility wrapper.

The formal reproduction entrypoint is validate_cholect50.py. This wrapper keeps
old commands working while avoiding two divergent validation scripts.
"""

from validate_cholect50 import main


if __name__ == "__main__":
    print("NOTE: rdv_validate_vid68.py is deprecated; forwarding to validate_cholect50.py")
    main()
