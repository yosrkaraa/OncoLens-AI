"""Windows integration test using a disposable local PostgreSQL 18 cluster."""
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

import psycopg2

BIN = Path(os.environ["ProgramFiles"]) / "PostgreSQL" / "18" / "bin"
ROOT = Path(__file__).resolve().parent


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def check_bootstrap(env):
    # Only the temporary server has these randomly generated credentials.
    with psycopg2.connect(host=env["DB_HOST"], port=env["DB_PORT"],
                          user=env["DB_USER"], password=env["DB_PASSWORD"],
                          dbname="postgres") as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT datname FROM pg_database")
            assert ("oncolens_db",) not in cur.fetchall()
            assert 180000 <= conn.server_version < 190000
    conn.close()
    print("PASS clean PostgreSQL 18 server", flush=True)
    port = str(free_port())
    env["ONCOLENS_TEST_PORT"] = port
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1",
         "--port", port, "--log-level", "warning"], env=env, cwd=ROOT)
    try:
        for _ in range(180):
            if server.poll() is not None:
                raise RuntimeError("Isolated backend exited during setup.")
            try:
                with urlopen(f"http://127.0.0.1:{port}/api/models", timeout=2) as res:
                    assert res.status == 200
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError("Isolated API startup timed out")
        subprocess.run(["node", "submission.test.mjs"], check=True, env=env, cwd=ROOT)
    finally:
        server.terminate()
        server.wait(timeout=20)

    # Reopen the app in a separate process and verify the committed submission.
    subprocess.run([sys.executable, "verify_storage.py", "1"], check=True, env=env, cwd=ROOT)
    with psycopg2.connect(host=env["DB_HOST"], port=env["DB_PORT"],
                          user=env["DB_USER"], password=env["DB_PASSWORD"],
                          dbname="oncolens_db") as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM new_observations")
            assert cur.fetchone() == (1,)
    conn.close()
    print("PASS automatic creation, import, browser submission and persistence", flush=True)


if __name__ == "__main__":
    env = dict(os.environ, DB_HOST="127.0.0.1", DB_USER="postgres",
               DB_NAME="oncolens_db", DB_PORT=str(free_port()),
               DB_PASSWORD=secrets.token_hex(24))
    with tempfile.TemporaryDirectory(prefix="oncolens-pg18-") as folder:
        data = Path(folder) / "pgdata"
        password_file = Path(folder) / "test-password"
        password_file.write_text(env["DB_PASSWORD"] + "\n", encoding="ascii")
        subprocess.run([BIN / "initdb.exe", "-D", data, "-U", "postgres",
                        "--auth=scram-sha-256", f"--pwfile={password_file}", "--no-locale",
                        "--encoding=UTF8", "--no-sync"], check=True)
        password_file.unlink()
        ctl = [BIN / "pg_ctl.exe", "-D", data, "-w"]
        subprocess.run([*ctl, "-l", Path(folder) / "test.log", "-o",
                        f"-h 127.0.0.1 -p {env['DB_PORT']}", "start"], check=True)
        try:
            check_bootstrap(env)
        finally:
            subprocess.run([*ctl, "stop", "-m", "fast"], check=True)

