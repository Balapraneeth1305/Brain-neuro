import argparse
import hashlib
import secrets
import sys

from sqlalchemy.exc import SQLAlchemyError

from database import SessionLocal
from models import ApiKey


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a NeuroTwin-3D API key.")
    parser.add_argument("--name", required=True, help="A label for the key, such as local-development.")
    args = parser.parse_args()

    if SessionLocal is None:
        parser.error("DATABASE_URL is not configured.")

    plaintext_key = secrets.token_urlsafe(32)
    key_hash = hashlib.sha256(plaintext_key.encode("utf-8")).hexdigest()
    with SessionLocal() as db:
        try:
            db.add(ApiKey(name=args.name, key_hash=key_hash))
            db.commit()
        except SQLAlchemyError:
            db.rollback()
            print("Could not save API key. Check DATABASE_URL and run migrations first.", file=sys.stderr)
            return 1

    print("Copy this API key now; it will not be shown again:")
    print(plaintext_key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
