"""
YAMNet siren detection - one independent audio timeline per stream
==================================================================

Every direction's audio is analysed independently, exactly like
every direction's video is analysed independently by YOLO:

    north.mp4 soundtrack -> NORTH siren score at time t
    south.mp4 soundtrack -> SOUTH siren score at time t
    ...

(The old code loaded ONE file, output/ambulance_audio.wav, and gave
it to NORTH, with 0.0 for the other three - that made NORTH the only
direction that could ever trigger.)

How a score is produced at stream time t:
  * the soundtrack is decoded once to 16 kHz mono (bundled ffmpeg
    from the imageio-ffmpeg package, else ffmpeg on PATH, else PyAV)
  * every AUDIO_HOP_SECONDS of stream time, YAMNet is run on the
    last AUDIO_WINDOW_SECONDS of audio ending at t (causal: never
    looks into the future, like a live microphone would)
  * the score is the max probability over the emergency classes
    (Siren, Ambulance (siren), Police car (siren), ...)

A stream without a soundtrack (south.mp4 has none) returns None, which
the fusion step treats as "vision-only" for that stream.
"""

import csv
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from config import config as cfg


def _ffmpeg_candidates():
    """ffmpeg executables to try: bundled (imageio-ffmpeg) first, then PATH."""
    candidates = []
    try:
        import imageio_ffmpeg
        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:   # noqa: BLE001 - package missing or no binary
        pass
    on_path = shutil.which("ffmpeg")
    if on_path:
        candidates.append(on_path)
    return candidates


def _decode_with_ffmpeg(exe, path, sample_rate):
    cmd = [
        exe, "-v", "error", "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1",
    ]
    result = subprocess.run(cmd, capture_output=True, check=False, timeout=120)
    if result.stdout:
        return np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0, None
    err = result.stderr.decode("utf-8", "replace")
    if "does not contain any stream" in err or "matches no streams" in err or not err.strip():
        return None, "no audio stream"
    return None, err.strip().splitlines()[-1]


def _decode_with_pyav(path, sample_rate):
    import av   # optional: pip install av
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return None, "no audio stream"
        resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
        chunks = []
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        if not chunks:
            return None, "no audio samples"
        return np.concatenate(chunks).astype(np.float32) / 32768.0, None


def load_audio_track(path, sample_rate=cfg.AUDIO_SAMPLE_RATE):
    """
    Decode a video's soundtrack to mono float32 at 16 kHz.
    Returns (waveform, None) or (None, reason). Tries, in order:
    bundled ffmpeg (imageio-ffmpeg), ffmpeg on PATH, PyAV.
    """
    if not Path(path).exists():
        return None, f"file not found: {path}"
    reasons = []
    for exe in _ffmpeg_candidates():
        try:
            waveform, reason = _decode_with_ffmpeg(exe, path, sample_rate)
        except (OSError, subprocess.TimeoutExpired) as exc:
            waveform, reason = None, str(exc)
        if waveform is not None:
            return waveform, None
        reasons.append(f"ffmpeg: {reason}")
        if "does not contain any stream" in reason or "no audio stream" in reason:
            return None, "video has no audio track"
    try:
        waveform, reason = _decode_with_pyav(path, sample_rate)
        if waveform is not None:
            return waveform, None
        reasons.append(f"pyav: {reason}")
    except ImportError:
        reasons.append("pyav not installed")
    except Exception as exc:   # noqa: BLE001
        reasons.append(f"pyav: {exc}")
    if not _ffmpeg_candidates():
        reasons.insert(0, "no audio decoder found - run: pip install imageio-ffmpeg")
    return None, "; ".join(reasons)


def decode_audio_track(path, sample_rate=cfg.AUDIO_SAMPLE_RATE):
    """Return mono float32 waveform in [-1, 1], or None."""
    return load_audio_track(path, sample_rate)[0]


def _broken_cache_folder(message):
    """Extract the TF-Hub cache folder named in a 'no saved_model.pb' error."""
    if "saved_model.pb" not in message:
        return None
    match = re.search(r"'([^']*tfhub_modules[\\/][0-9a-f]+)'", message)
    return Path(match.group(1)) if match else None


def _find_cached_savedmodel(cache_dir):
    """A complete YAMNet SavedModel folder inside the cache, or None."""
    cache_dir = Path(cache_dir)
    if not cache_dir.exists():
        return None
    for folder in sorted(cache_dir.iterdir()):
        if (folder.is_dir()
                and (folder / "saved_model.pb").exists()
                and (folder / "variables" / "variables.index").exists()
                and (folder / "assets" / "yamnet_class_map.csv").exists()):
            return folder
    return None


def _download_savedmodel(handle, cache_dir):
    """
    Download the compressed SavedModel (TF-Hub / Kaggle Models serve a
    .tar.gz for '?tf-hub-format=compressed') into cache_dir/yamnet_1
    without tensorflow_hub. Returns the folder or None on any failure.
    """
    if not str(handle).startswith("http"):
        return None
    import tarfile
    import tempfile
    import urllib.request

    cache_dir = Path(cache_dir)
    target = cache_dir / "yamnet_1"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        url = str(handle).rstrip("/") + "?tf-hub-format=compressed"
        with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
            archive = Path(tmp) / "yamnet.tar.gz"
            urllib.request.urlretrieve(url, archive)
            unpack = Path(tmp) / "unpacked"
            with tarfile.open(archive, "r:gz") as tar:
                tar.extractall(unpack)
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            shutil.move(str(unpack), str(target))
        return _find_cached_savedmodel(cache_dir)
    except Exception:          # noqa: BLE001 - fall back to tensorflow_hub
        if target.exists() and not (target / "saved_model.pb").exists():
            shutil.rmtree(target, ignore_errors=True)
        return None


class YamnetModel:
    """Loads YAMNet once; shared by all four streams."""

    def __init__(self, handle=cfg.YAMNET_MODEL_HANDLE):
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")          # hide deprecation warnings
        try:
            import absl.logging
            absl.logging.set_verbosity(absl.logging.ERROR)
        except ImportError:
            pass

        local = Path(handle) if not str(handle).startswith("http") else None
        if local is not None and not local.is_absolute():
            local = cfg.PROJECT_ROOT / local
        if local is not None and local.exists():
            # Offline: a downloaded/extracted YAMNet SavedModel folder.
            self.model = tf.saved_model.load(str(local))
        else:
            cached = _find_cached_savedmodel(cfg.PROJECT_ROOT / cfg.YAMNET_CACHE_DIR)
            if cached is None:
                cached = _download_savedmodel(handle, cfg.PROJECT_ROOT / cfg.YAMNET_CACHE_DIR)
            if cached is not None:
                # Load the SavedModel directly with TensorFlow. This does not
                # import tensorflow_hub, which breaks with some TF/Keras
                # version mixes ("RecursionError ... _tfll_keras_version").
                self.model = tf.saved_model.load(str(cached))
            else:
                self.model = self._load_from_hub(handle)

        class_map_path = self.model.class_map_path().numpy().decode("utf-8")
        with tf.io.gfile.GFile(class_map_path) as f:
            names = [row["display_name"] for row in csv.DictReader(f)]
        self.class_indices = [
            names.index(n) for n in cfg.YAMNET_EMERGENCY_CLASSES if n in names
        ]
        self.class_labels = [names[i] for i in self.class_indices]
        if not self.class_indices:
            raise RuntimeError("YAMNet class map has none of the siren classes")

    @staticmethod
    def _load_from_hub(handle):
        """
        Download through TF-Hub into a cache folder INSIDE the project
        (default Windows location is %TEMP%, which gets half-deleted and
        then fails with "contains neither 'saved_model.pb' nor
        'saved_model.pbtxt'"). A broken/partial cache folder is deleted
        and the download is retried once.
        """
        cache = cfg.PROJECT_ROOT / cfg.YAMNET_CACHE_DIR
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TFHUB_CACHE_DIR", str(cache))
        import tensorflow_hub as hub

        for attempt in (1, 2):
            try:
                return hub.load(handle)
            except Exception as exc:   # noqa: BLE001 - TF raises several types
                broken = _broken_cache_folder(str(exc))
                if attempt == 2 or broken is None:
                    raise
                shutil.rmtree(broken, ignore_errors=True)
                lock = Path(str(broken) + ".lock")
                if lock.exists():
                    lock.unlink()
        return None

    def siren_detail(self, waveform):
        """(best emergency-class score, that class name) for one window."""
        scores, _, _ = self.model(waveform.astype(np.float32))
        scores = scores.numpy()
        if scores.size == 0:
            return 0.0, None
        per_class = scores[:, self.class_indices].max(axis=0)
        best = int(np.argmax(per_class))
        return float(per_class[best]), self.class_labels[best]

    def siren_score(self, waveform):
        return self.siren_detail(waveform)[0]


class StreamAudio:
    """Causal, time-aligned siren score for ONE direction."""

    def __init__(self, direction, waveform, scorer):
        self.direction = direction
        self.waveform = waveform
        self.scorer = scorer                  # object with siren_score(waveform)
        self._cache_time = None
        self._cache_score = None
        self.last_label = None         # YAMNet class behind the last score

    @property
    def available(self):
        return self.waveform is not None and self.scorer is not None

    def score_at(self, stream_time):
        if not self.available:
            return None
        hop = cfg.AUDIO_HOP_SECONDS
        slot = int(stream_time / hop)
        if slot == self._cache_time:
            return self._cache_score

        sr = cfg.AUDIO_SAMPLE_RATE
        end = int(min(len(self.waveform), (slot * hop + hop) * sr))
        start = max(0, end - int(cfg.AUDIO_WINDOW_SECONDS * sr))
        window = self.waveform[start:end]
        label = None
        if len(window) < int(0.5 * sr):
            # Too little audio (start of stream / past end of track).
            score = 0.0
        elif hasattr(self.scorer, "siren_detail"):
            score, label = self.scorer.siren_detail(window)
        else:
            score = self.scorer.siren_score(window)
        self._cache_time, self._cache_score, self.last_label = slot, score, label
        return score


def build_stream_audio(stream_config, log=print):
    """
    Create one StreamAudio per direction. Never raises: problems are
    logged and the affected stream runs vision-only.
    """
    scorer = None
    if cfg.AUDIO_ENABLED:
        try:
            log("[AUDIO] loading YAMNet ...")
            scorer = YamnetModel()
            log("[AUDIO] YAMNet loaded")
        except Exception as exc:   # noqa: BLE001 - report any load failure
            log(f"[AUDIO] YAMNet unavailable ({exc}); all streams vision-only")

    audio = {}
    for direction, source in stream_config.items():
        path = cfg.AUDIO_OVERRIDES.get(direction) or source
        waveform = None
        if scorer is not None and isinstance(path, str):
            full = cfg.PROJECT_ROOT / path
            waveform, reason = load_audio_track(full if full.exists() else path)
            if waveform is None:
                log(f"[AUDIO] {direction}: no audio ({reason}) -> vision-only")
            else:
                log(f"[AUDIO] {direction}: {len(waveform)/cfg.AUDIO_SAMPLE_RATE:.1f}s of audio")
        audio[direction] = StreamAudio(direction, waveform, scorer)
    return audio
