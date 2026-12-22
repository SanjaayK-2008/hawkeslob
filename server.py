import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
CPP_ENGINE = os.path.join(ROOT, "build", "hawkeslob_backend.exe")
if not os.path.exists(CPP_ENGINE):
    CPP_ENGINE = os.path.join(ROOT, "build", "hawkeslob_backend")

engine = None
engine_lock = threading.Lock()


def build_cpp_executable(target, source):
    build_dir = os.path.join(ROOT, "build")
    os.makedirs(build_dir, exist_ok=True)
    cmake = shutil.which("cmake")
    if cmake:
        subprocess.run(
            [cmake, "-S", ROOT, "-B", build_dir],
            cwd=ROOT, check=True, capture_output=True, text=True,
        )
        subprocess.run(
            [cmake, "--build", build_dir, "--target", target],
            cwd=ROOT, check=True, capture_output=True, text=True,
        )
        candidates = [
            os.path.join(build_dir, target + ".exe"),
            os.path.join(build_dir, target),
        ]
        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate
    compiler = shutil.which("g++")
    if not compiler:
        raise RuntimeError("No CMake or g++ toolchain available")
    suffix = ".exe" if os.name == "nt" else ""
    output = os.path.join(build_dir, target + suffix)
    common_sources = [
        os.path.join(ROOT, "src", "Hawkes.cpp"),
        os.path.join(ROOT, "src", "Queue.cpp"),
        os.path.join(ROOT, "src", "MatchingEngine.cpp"),
        os.path.join(ROOT, "src", "Inference.cpp"),
        os.path.join(ROOT, "src", "CoupledSystem.cpp"),
        os.path.join(ROOT, "src", "Experiments.cpp"),
        os.path.join(ROOT, "src", "DecisionEngine.cpp"),
        os.path.join(ROOT, "src", "Advanced.cpp"),
    ]
    command = [compiler, "-std=c++17", "-I", os.path.join(ROOT, "include"),
               os.path.join(ROOT, "tests", source)] + common_sources + ["-o", output]
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    return output


def ensure_cpp_executables():
    global CPP_ENGINE
    if not os.path.isfile(CPP_ENGINE):
        CPP_ENGINE = build_cpp_executable("hawkeslob_backend", "BackendMain.cpp")
    experiment = os.path.join(ROOT, "build", "hawkeslob_experiment.exe")
    if not os.path.isfile(experiment):
        if os.name == "nt":
            build_cpp_executable("hawkeslob_experiment", "ExperimentMain.cpp")
        else:
            candidate = os.path.join(ROOT, "build", "hawkeslob_experiment")
            if not os.path.isfile(candidate):
                build_cpp_executable("hawkeslob_experiment", "ExperimentMain.cpp")


def get_engine():
    global engine
    if engine is None or engine.poll() is not None:
        if not os.path.exists(CPP_ENGINE):
            raise RuntimeError("C++ matching engine executable not found")
        engine = subprocess.Popen(
            [CPP_ENGINE],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
    return engine


def cpp_command(command):
    with engine_lock:
        process = get_engine()
        process.stdin.write(command + "\n")
        process.stdin.flush()
        line = process.stdout.readline().strip()
        if not line:
            raise RuntimeError("C++ matching engine returned no response")
        return line


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            try:
                ensure_cpp_executables()
                self.send_json(200, {
                    "status": "ok",
                    "engine": os.path.basename(CPP_ENGINE),
                })
            except Exception as error:
                self.send_json(503, {"status": "error", "error": str(error)})
        elif path == "/":
            file_path = os.path.join(ROOT, "index.html")
            with open(file_path, "rb") as source:
                body = source.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/matching/snapshot":
            try:
                line = cpp_command("snapshot")
                fields = line.split()
                result = {
                    "bid": float(fields[1].split("=")[1]),
                    "ask": None if fields[2].split("=")[1] == "inf"
                           else float(fields[2].split("=")[1]),
                    "spread": float(fields[3].split("=")[1]),
                    "mid": float(fields[4].split("=")[1]),
                    "micro": float(fields[5].split("=")[1]),
                    "imbalance": float(fields[6].split("=")[1]),
                    "live": int(fields[7].split("=")[1]),
                    "trades": int(fields[8].split("=")[1]),
                    "invariants": fields[9].split("=")[1] == "true",
                }
                self.send_json(200, result)
            except Exception as error:
                self.send_json(500, {"error": str(error)})
        elif path == "/api/experiments":
            csv_path = os.path.join(ROOT, "experiment.csv")
            if not os.path.exists(csv_path):
                self.send_json(404, {"error": "experiment.csv not found"})
                return
            with open(csv_path, "r", encoding="utf-8") as source:
                lines = source.read().splitlines()
            self.send_json(200, {"csv": lines})
        elif path == "/api/experiments/export":
            csv_path = os.path.join(ROOT, "experiment.csv")
            if not os.path.exists(csv_path):
                self.send_json(404, {"error": "experiment.csv not found"})
                return
            with open(csv_path, "rb") as source:
                body = source.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/csv")
            self.send_header("Content-Disposition",
                             'attachment; filename="experiment.csv"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/matching/trades":
            try:
                snapshot = cpp_command("snapshot")
                trade_count = int(snapshot.split()[8].split("=")[1])
                trades = []
                for index in range(trade_count):
                    trade_line = cpp_command(f"trade {index}")
                    fields = trade_line.split()
                    if len(fields) != 5:
                        raise RuntimeError("Malformed C++ trade record")
                    trades.append({
                        "buyOrderId": int(fields[0]),
                        "sellOrderId": int(fields[1]),
                        "price": float(fields[2]),
                        "quantity": int(fields[3]),
                        "timestamp": float(fields[4]),
                    })
                self.send_json(200, {"trades": trades})
            except (ValueError, RuntimeError) as error:
                self.send_json(500, {"error": str(error)})
        else:
            if path.startswith("/"):
                file_path = os.path.join(ROOT, path.lstrip("/"))
                if os.path.isfile(file_path):
                    with open(file_path, "rb") as source:
                        body = source.read()
                    types = {".html": "text/html; charset=utf-8",
                             ".js": "text/javascript; charset=utf-8",
                             ".css": "text/css; charset=utf-8",
                             ".csv": "text/csv; charset=utf-8"}
                    ext = os.path.splitext(file_path)[1]
                    self.send_response(200)
                    self.send_header("Content-Type", types.get(ext, "application/octet-stream"))
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
            self.send_json(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError:
            self.send_json(400, {"error": "invalid JSON"})
            return
        if path == "/api/advanced/model":
            try:
                self_param = float(payload["self"])
                cross = float(payload["cross"])
                beta = float(payload["beta"])
                line = cpp_command(f"model {self_param} {cross} {beta}")
                if line.startswith("error"):
                    raise ValueError(line)
                tokens = line.split()
                radius = float(tokens[1].split("=")[1])
                matrix = []
                for token in tokens[2:]:
                    values = token.split("row")[1].split(",", 1)[1]
                    matrix.append([float(v) for v in values.split(",")])
                self.send_json(200, {"spectralRadius": radius, "matrix": matrix})
            except (KeyError, ValueError, RuntimeError) as error:
                self.send_json(400, {"error": str(error)})
        elif path == "/api/advanced":
            try:
                line = cpp_command("advanced")
                values = {}
                for token in line.split()[1:]:
                    key, value = token.split("=", 1)
                    values[key] = float(value)
                self.send_json(200, values)
            except (ValueError, RuntimeError) as error:
                self.send_json(500, {"error": str(error)})
        elif path == "/api/matching/orders":
            try:
                order_type = payload["type"]
                side = payload["side"]
                quantity = int(payload["quantity"])
                timestamp = float(payload.get("timestamp", 1.0))
                if side not in ("bid", "ask") or quantity <= 0:
                    raise ValueError("invalid side or quantity")
                if order_type == "limit":
                    price = float(payload["price"])
                    if price <= 0:
                        raise ValueError("invalid price")
                    line = cpp_command(
                        f"limit {side} {price} {quantity} {timestamp}")
                elif order_type == "market":
                    line = cpp_command(
                        f"market {side} {quantity} {timestamp}")
                else:
                    raise ValueError("invalid order type")
                if line.startswith("error"):
                    raise ValueError(line)
                order_id = int(line.split()[1])
                self.send_json(200, {"orderId": order_id,
                                     "snapshot": cpp_command("snapshot")})
            except (KeyError, ValueError, RuntimeError) as error:
                self.send_json(400, {"error": str(error)})
        elif path == "/api/matching/cancel":
            try:
                order_id = int(payload["orderId"])
                result = cpp_command(f"cancel {order_id}")
                self.send_json(200, {"cancelled": result == "true"})
            except (KeyError, ValueError, RuntimeError) as error:
                self.send_json(400, {"error": str(error)})
        elif path == "/api/matching/reset":
            try:
                result = cpp_command("reset")
                self.send_json(200, {"reset": result == "reset"})
            except RuntimeError as error:
                self.send_json(400, {"error": str(error)})
        elif path == "/api/experiments/run":
            try:
                horizon = float(payload.get("horizon", 50.0))
                seeds = int(payload.get("seeds", 5))
                if horizon <= 0 or seeds <= 0 or seeds > 1000:
                    raise ValueError("invalid experiment parameters")
                experiment = os.path.join(ROOT, "build", "hawkeslob_experiment.exe")
                if not os.path.exists(experiment):
                    experiment = os.path.join(ROOT, "build", "hawkeslob_experiment")
                result = subprocess.run(
                    [experiment, str(horizon), str(seeds),
                     os.path.join(ROOT, "experiment.csv")],
                    cwd=ROOT, text=True, capture_output=True, timeout=120)
                if result.returncode != 0:
                    raise RuntimeError(result.stderr.strip() or "C++ experiment failed")
                self.send_json(200, {"stored": "experiment.csv",
                                     "output": result.stdout.strip()})
            except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                self.send_json(400, {"error": str(error)})
        else:
            self.send_json(404, {"error": "not found"})


if __name__ == "__main__":
    ensure_cpp_executables()
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    print(f"HawkesLOB backend listening on http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
