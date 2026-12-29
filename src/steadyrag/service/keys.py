"""Stage 9: API keys for dummy users, for the load tests and the production stress test.

`python -m steadyrag.service.keys --users 20 --out DIR` writes two files:
- DIR/keys.json, for the server (STEADYRAG_KEYS_FILE): the SHA-256 of each key and its
  user id. The server never holds a key itself, so a leaked file lets nobody in.
- DIR/users.json, for the load tester: each user id with its key. Keep it out of git.

Keys are 32 random bytes from `secrets`, so they cannot be guessed. Requests send
"Authorization: Bearer <key>", and the user id in the body must be the key's user.
Existing files are kept unless --force, so rerunning a notebook keeps the same users.
"""

import argparse
import hashlib
import json
import secrets
from pathlib import Path

PREFIX = "srk_"


def digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def create(n: int, out_dir: Path, force: bool = False, prefix: str = "user") -> list[dict]:
    out_dir = Path(out_dir)
    users_path, keys_path = out_dir / "users.json", out_dir / "keys.json"
    if users_path.exists() and keys_path.exists() and not force:
        users = json.loads(users_path.read_text())
        if len(users) >= n:
            return users
    users = [{"user_id": f"{prefix}{i:02d}", "key": PREFIX + secrets.token_urlsafe(32)} for i in range(1, n + 1)]
    out_dir.mkdir(parents=True, exist_ok=True)
    users_path.write_text(json.dumps(users, indent=2) + "\n")
    users_path.chmod(0o600)
    keys_path.write_text(json.dumps({digest(u["key"]): u["user_id"] for u in users}, indent=2) + "\n")
    return users


def load_keys(path) -> dict[str, str]:
    """{sha256 of key: user id}."""
    return json.loads(Path(path).read_text())


def user_for(key: str, keys: dict[str, str]) -> str | None:
    return keys.get(digest(key))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--users", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--force", action="store_true", help="replace existing keys")
    args = parser.parse_args()
    users = create(args.users, args.out, args.force)
    print(f"{len(users)} users; server keys: {args.out / 'keys.json'}; client keys: {args.out / 'users.json'}")


if __name__ == "__main__":
    main()
