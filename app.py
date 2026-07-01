"""
Flask backend for the Agno Experiment POC.
Serves experiment results and provides an API for running new experiments.
"""

import json
import os
import threading
from typing import Optional

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)

RESULTS_FILE = os.path.join(os.path.dirname(__file__), "experiment_results.json")
RUNNING_LOCK = threading.Lock()
is_running = False


def load_results() -> Optional[dict]:
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/results")
def api_results():
    data = load_results()
    if data is None:
        return jsonify({"status": "no_results", "message": "No experiment results yet. Run the experiment first."}), 404
    return jsonify({"status": "ok", "data": data})


@app.route("/api/summary")
def api_summary():
    data = load_results()
    if data is None:
        return jsonify({"status": "no_results"}), 404

    # Build a compact summary for the dashboard
    summary = {
        "experiment_id": data.get("experiment_id"),
        "timestamp": data.get("timestamp"),
        "config": data.get("config"),
        "aggregate": data.get("aggregate"),
        "by_complexity": data.get("by_complexity"),
        "hypothesis_results": {
            k: {key: val for key, val in v.items() if key != "evidence"}
            for k, v in data.get("hypothesis_results", {}).items()
        },
    }
    return jsonify({"status": "ok", "data": summary})


@app.route("/api/trials")
def api_trials():
    data = load_results()
    if data is None:
        return jsonify({"status": "no_results"}), 404

    trials = data.get("trials", [])
    # Strip long output for listing
    compact = []
    for t in trials:
        row = {k: v for k, v in t.items() if k != "output"}
        row["output_preview"] = (t.get("output", "") or "")[:200] + "..."
        compact.append(row)
    return jsonify({"status": "ok", "data": compact})


@app.route("/api/trial/<topic_id>")
def api_trial_detail(topic_id):
    data = load_results()
    if data is None:
        return jsonify({"status": "no_results"}), 404

    matches = [t for t in data.get("trials", []) if t.get("topic_id") == topic_id]
    if not matches:
        return jsonify({"status": "not_found"}), 404
    return jsonify({"status": "ok", "data": matches})


@app.route("/api/hypotheses")
def api_hypotheses():
    data = load_results()
    if data is None:
        return jsonify({"status": "no_results"}), 404

    hyp = data.get("hypothesis_results", {})
    result = {}
    for k, v in hyp.items():
        result[k] = {key: val for key, val in v.items() if key != "evidence"}
    return jsonify({"status": "ok", "data": result})


@app.route("/api/run", methods=["POST"])
def api_run_experiment():
    global is_running
    with RUNNING_LOCK:
        if is_running:
            return jsonify({"status": "already_running", "message": "Experiment is already running."}), 409
        is_running = True

    def _run():
        global is_running
        try:
            from experiment import run_full_experiment
            seeds = 2
            results = run_full_experiment(seeds=seeds)
            with open(RESULTS_FILE, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        finally:
            with RUNNING_LOCK:
                is_running = False

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return jsonify({"status": "started", "message": "Experiment started in background."})


@app.route("/api/status")
def api_status():
    return jsonify({
        "running": is_running,
        "has_results": os.path.exists(RESULTS_FILE),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
