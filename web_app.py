#!/usr/bin/env python3
"""
AudioEngine - Flask Web Application
A web interface for generating high-quality noise for sleep and focus
"""

import os
import uuid
import hmac
import random
import threading
import time
import json
import traceback
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file, Response
from app import BabyNoiseEngineOptimized

app = Flask(__name__)
app.config['SECRET_KEY'] = os.urandom(24)

# Directory for generated audio files
OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# Store for active tasks and their progress
tasks = {}
tasks_lock = threading.Lock()

# Maximum number of generations running at once (each is a CPU-heavy two-pass job)
MAX_CONCURRENT_GENERATIONS = 2

# How long completed/failed tasks are kept before being reaped
TASK_RETENTION_SECONDS = 3600

# Admin token required for the /cleanup endpoint. If unset, /cleanup is disabled.
ADMIN_TOKEN = os.environ.get('CLEANUP_TOKEN')


class GenerationTask:
    """Represents a noise generation task"""
    def __init__(self, task_id, noise_type, duration_minutes, seed, preset=None, correlation=None, vary=0.0):
        self.task_id = task_id
        self.noise_type = noise_type
        self.duration_minutes = duration_minutes
        self.seed = seed
        self.preset = preset
        self.correlation = correlation
        self.vary = vary
        self.progress = 0
        self.status = 'pending'  # pending, generating, complete, error
        self.filename = None
        self.error_message = None
        self.warning = None  # e.g. rendered below the loudness target
        self.created_at = datetime.now()

    def to_dict(self):
        return {
            'task_id': self.task_id,
            'noise_type': self.noise_type,
            'duration_minutes': self.duration_minutes,
            'seed': self.seed,
            'preset': self.preset,
            'correlation': self.correlation,
            'vary': self.vary,
            'progress': self.progress,
            'status': self.status,
            'filename': self.filename,
            'error_message': self.error_message,
            'warning': self.warning
        }


def generate_noise_worker(task_id):
    """Background worker for noise generation"""
    with tasks_lock:
        task = tasks.get(task_id)
        if not task:
            return
        task.status = 'generating'

    try:
        # Create progress callback
        def progress_callback(stage, percent):
            with tasks_lock:
                if task_id in tasks:
                    tasks[task_id].progress = percent

        # Unique filename: the task id part keeps two identical requests
        # started in the same second from writing the same file.
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        base = task.preset or task.noise_type
        vary_tag = f"_vary{int(round(task.vary * 100))}" if task.vary > 0 else ""
        filename = f"{base}_{task.duration_minutes}min{vary_tag}_seed{task.seed}_{timestamp}_{task_id[:8]}.flac"
        filepath = os.path.join(OUTPUTS_DIR, filename)

        # Create engine and generate
        duration_str = f"{task.duration_minutes} mins"
        engine = BabyNoiseEngineOptimized(
            noise_type=task.noise_type,
            duration_str=duration_str,
            sample_rate=48000,
            bit_depth=24,
            seed=task.seed,
            preset=task.preset,
            correlation=task.correlation,
            vary=task.vary
        )

        engine.generate_and_save_optimized(filepath, progress_callback)

        # Update task on completion
        with tasks_lock:
            if task_id in tasks:
                tasks[task_id].status = 'complete'
                tasks[task_id].progress = 100
                tasks[task_id].filename = filename
                tasks[task_id].warning = engine.render_warning

    except Exception:
        with tasks_lock:
            if task_id in tasks:
                tasks[task_id].status = 'error'
                # Generic message to the client; full detail stays in the server log
                tasks[task_id].error_message = 'Generation failed unexpectedly'
        print(f"Error generating noise (task {task_id}):")
        traceback.print_exc()


@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')


@app.route('/presets')
def list_presets():
    """Available spectral presets (id -> description)"""
    from presets import PRESETS, refresh_custom_presets
    refresh_custom_presets()  # pick up presets saved since startup
    return jsonify({pid: p['description'] for pid, p in PRESETS.items()})


@app.route('/generate', methods=['POST'])
def start_generation():
    """Start a new noise generation task"""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'error': 'Request body must be a JSON object'}), 400

    # Validate input: either a preset or a noise family (aliased to a preset
    # by the engine). Unknown extra JSON fields are ignored.
    preset = data.get('preset') or None
    if preset is not None:
        from presets import PRESETS, refresh_custom_presets
        refresh_custom_presets()  # pick up presets saved since startup
        if preset not in PRESETS:
            return jsonify({'error': f"Invalid preset. See /presets"}), 400
        # Keep the noise family consistent with the preset for metadata
        noise_type = preset.split('_')[0]
    else:
        noise_type = (data.get('noise_type') or 'white').lower()
        if noise_type not in ['white', 'pink', 'brown']:
            return jsonify({'error': 'Invalid noise type'}), 400

    try:
        duration_minutes = int(data.get('duration', 60))
        if duration_minutes < 1 or duration_minutes > 720:
            return jsonify({'error': 'Duration must be between 1 and 720 minutes'}), 400
    except (ValueError, TypeError):
        return jsonify({'error': 'Invalid duration'}), 400

    # Handle seed
    seed = data.get('seed')
    if seed is None or seed == '' or seed == 'random':
        seed = random.randint(0, 2147483647)
    else:
        try:
            seed = int(seed)
        except (ValueError, TypeError):
            return jsonify({'error': 'Invalid seed value'}), 400
    # The engine renders with seed & 0x7FFFFFFF. Name the file and answer the
    # client with that effective value, so the UI, the filename and the FLAC
    # metadata always show the same seed.
    seed &= 0x7FFFFFFF

    # Handle stereo correlation (optional; None = preset default)
    correlation = data.get('correlation')
    if correlation is not None and correlation != '':
        try:
            correlation = float(correlation)
            if not (-1.0 <= correlation <= 1.0):
                raise ValueError
        except (ValueError, TypeError):
            return jsonify({'error': 'Invalid correlation (must be -1.0 to 1.0)'}), 400
    else:
        correlation = None

    # Handle spectral variation amount (0 = exact preset)
    vary = data.get('vary') or 0.0
    try:
        vary = float(vary)
        if not (0.0 <= vary <= 1.0):
            raise ValueError
    except (ValueError, TypeError):
        return jsonify({'error': 'Invalid vary (must be 0.0 to 1.0)'}), 400

    # Reap finished tasks older than the retention window so the dict can't grow forever
    with tasks_lock:
        now = datetime.now()
        stale = [
            tid for tid, t in tasks.items()
            if t.status in ('complete', 'error')
            and (now - t.created_at).total_seconds() > TASK_RETENTION_SECONDS
        ]
        for tid in stale:
            del tasks[tid]

        # Refuse new work when too many generations are already running
        active = sum(1 for t in tasks.values() if t.status in ('pending', 'generating'))
        if active >= MAX_CONCURRENT_GENERATIONS:
            return jsonify({'error': 'Server is busy with another generation, try again later'}), 429

        # Create task
        task_id = str(uuid.uuid4())
        task = GenerationTask(task_id, noise_type, duration_minutes, seed, preset, correlation, vary)
        tasks[task_id] = task

    # Start background thread
    thread = threading.Thread(target=generate_noise_worker, args=(task_id,))
    thread.daemon = True
    thread.start()

    return jsonify({
        'task_id': task_id,
        'seed': seed,
        'message': 'Generation started'
    })


@app.route('/progress/<task_id>')
def get_progress(task_id):
    """Get progress of a generation task"""
    with tasks_lock:
        task = tasks.get(task_id)
        if not task:
            return jsonify({'error': 'Task not found'}), 404
        return jsonify(task.to_dict())


@app.route('/progress-stream/<task_id>')
def progress_stream(task_id):
    """Server-Sent Events endpoint for real-time progress updates"""
    def generate():
        while True:
            with tasks_lock:
                task = tasks.get(task_id)
                if not task:
                    yield f"data: {json.dumps({'error': 'Task not found'})}\n\n"
                    break

                data = task.to_dict()

            yield f"data: {json.dumps(data)}\n\n"

            if data['status'] in ['complete', 'error']:
                break

            time.sleep(0.5)  # Update every 500ms

    return Response(
        generate(),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive',
            'X-Accel-Buffering': 'no'
        }
    )


@app.route('/download/<filename>')
def download_file(filename):
    """Download a generated audio file"""
    # Security: only allow downloading from outputs directory
    # and prevent path traversal
    safe_filename = os.path.basename(filename)
    filepath = os.path.join(OUTPUTS_DIR, safe_filename)

    # Finished renders only: a render in progress is '<name>.flac.part'
    if not safe_filename.lower().endswith('.flac') or not os.path.isfile(filepath):
        return jsonify({'error': 'File not found'}), 404

    return send_file(
        filepath,
        mimetype='audio/flac',
        as_attachment=True,
        download_name=safe_filename
    )


@app.route('/cleanup', methods=['POST'])
def cleanup_old_files():
    """Clean up old generated files (admin endpoint, requires CLEANUP_TOKEN)"""
    supplied = request.headers.get('X-Admin-Token') or ''
    if not ADMIN_TOKEN or not hmac.compare_digest(
            supplied.encode('utf-8'), ADMIN_TOKEN.encode('utf-8')):
        return jsonify({'error': 'Forbidden'}), 403
    # Remove files older than 1 hour
    cutoff = time.time() - 3600
    removed = 0

    for filename in os.listdir(OUTPUTS_DIR):
        if filename.startswith('.'):
            continue  # Keep dotfiles like .gitkeep
        filepath = os.path.join(OUTPUTS_DIR, filename)
        if os.path.isfile(filepath) and os.path.getmtime(filepath) < cutoff:
            try:
                os.remove(filepath)
                removed += 1
            except OSError:
                pass

    # Also clean up old finished tasks. A task still pending or generating is
    # kept however old it is: a long render must not lose its progress and
    # result, nor stop counting toward the concurrency limit.
    with tasks_lock:
        old_tasks = [
            tid for tid, task in tasks.items()
            if task.status in ('complete', 'error')
            and (datetime.now() - task.created_at).total_seconds() > TASK_RETENTION_SECONDS
        ]
        for tid in old_tasks:
            del tasks[tid]

    return jsonify({'removed_files': removed, 'removed_tasks': len(old_tasks)})


if __name__ == '__main__':
    print("=" * 60)
    print("AudioEngine - Web Interface")
    print("=" * 60)
    print(f"Output directory: {OUTPUTS_DIR}")
    print(f"Cleanup endpoint: {'enabled (token required)' if ADMIN_TOKEN else 'disabled (set CLEANUP_TOKEN to enable)'}")
    print("Starting Flask server...")
    print("Open http://127.0.0.1:5000 in your browser")
    print("=" * 60)
    # Debug mode is off by default; enable explicitly with FLASK_DEBUG=1
    debug = os.environ.get('FLASK_DEBUG', '').lower() in ('1', 'true', 'yes')
    app.run(debug=debug, threaded=True, port=5000)
