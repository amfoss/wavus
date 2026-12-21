"""Audio recording logic, with no GUI or command-line interaction.

Install dependencies with: python -m pip install sounddevice soundfile
"""

import os
import queue
import tempfile
import threading
from pathlib import Path 

import sounddevice as sd
import soundfile as sf


SAMPLE_RATE = 44_100
BLOCK_SIZE = 1024
class RecorderError(Exception):
    """Raised when the Recorder cannot create a temporary WAV file."""

class Recorder:
    """Record microphone audio to a temporary WAV until stop() is called.

    Public methods for another file to call:
      start(), pause(), resume(), stop(), get_timeline_info(),
      play_from(), seek_playback(), get_playback_frame(),
      stop_playback(), discard()
    """



    def __init__(self, channels=1, device=None, sample_rate=SAMPLE_RATE):
        """Create a recorder; channels=1 is mono and channels=2 is stereo."""
        if not isinstance(channels, int) or channels < 1:
            raise ValueError("channels must be a positive integer")
        self.device = device
        self.sample_rate = sample_rate
        self.channels = channels
        self.temp_path = None
        self.stream = None
        self.audio_queue = None
        self.writer_thread = None
        self.recording = False
        self.paused = False
        self.playback_stream = None
        self.playback_file = None
        self._playback_lock = threading.Lock()
        self.capture_enabled = False

    def prepare_input(self):
        """Open the selected input now; callbacks discard audio until start()."""
        if self.stream is None:
            self._open_input_stream()

    def start(self):
        """Start a new recording and create its temporary WAV file."""
        if self.recording:
            return
        if self.temp_path is not None:
            self.discard()
        try:
            handle, path = tempfile.mkstemp(prefix="audio-recording-", suffix=".wav")
            os.close(handle)
        except OSError as exc:
            raise RecorderError(f"Could not create temporary audio file: {exc}") from exc
        self.temp_path = Path(path)
        self.capture_enabled = True
        self.recording = True
        self.paused = False
        self._open_writer(mode="w")
        try:
            if self.stream is None:
                self._open_input_stream()
        except Exception:
            self._close_writer()
            self.recording = False
            self.temp_path.unlink(missing_ok=True)
            self.temp_path = None
            raise

    def pause(self):
        """Pause capture and close the temporary WAV so it can be played."""
        if not self.recording or self.paused:
            return
        self._close_input_stream()
        self.capture_enabled = False
        self._close_writer()
        self.paused = True

    def resume(self):
        """Continue appending audio to the same temporary WAV."""
        if not self.recording or not self.paused:
            return
        self.stop_playback()
        self._open_writer(mode="r+")
        try:
            self.capture_enabled = True
            if self.stream is None:
                self._open_input_stream()
            self.paused = False
        except Exception:
            self._close_writer()
            raise

    def stop(self):
        """Finish recording and return the temporary WAV path.

        The caller chooses whether to copy/move that file to a permanent location.
        Call discard() when finished with the temporary copy.
        """
        if not self.recording:
            return self.temp_path
        self.stop_playback()
        if not self.paused:
            self._close_input_stream()
            self._close_writer()
        self.recording = False
        self.paused = False
        return self.temp_path
    

    def get_timeline_info(self):
        """Return the recording length in frames and its sample rate."""
        if self.temp_path is None:
            return 0, self.sample_rate
        try:
            info = sf.info(str(self.temp_path))
            return info.frames, info.samplerate
        except sf.SoundFileError as exc:
            raise RecorderError(f"Could not read temporary audio file: {exc}") from exc

    def save(self, destination, format="wav"):
        """Save the stopped recording as WAV or FLAC."""
        if self.temp_path is None:
            raise RuntimeError("There is no recording to save")

        format = format.lower()
        if format not in ("wav", "flac"):
            raise ValueError(f"Unsupported audio format: {format}")
        try:
            audio, sample_rate = sf.read(
                str(self.temp_path), dtype="float32", always_2d=True
            )
            sf.write(
                str(destination), audio, sample_rate, format=format.upper()
            )
        except (sf.SoundFileError, OSError) as exc:
            raise RecorderError(f"Failed to save audio to {destination}: {exc}") from exc

    def play_from(self, frame=0):
        """Play the current temporary WAV. Recording must be paused first."""
        if self.temp_path is None or (self.recording and not self.paused):
            return
        self.stop_playback()
        try:
            self.playback_file = sf.SoundFile(str(self.temp_path), mode="r")
            frame = max(0, min(int(frame), self.playback_file.frames))
            self.playback_file.seek(frame)
        except sf.SoundFileError as exc:
            self._close_playback_file()
            raise RecorderError(f"Could not open temporary audio file for playback: {exc}") from exc

        def callback(outdata, frames, time_info, status):
            if status:
                print("Audio output status:", status)
            with self._playback_lock:
                if self.playback_file is None:
                    outdata.fill(0)
                    raise sd.CallbackStop()
                audio = self.playback_file.read(frames, dtype="float32", always_2d=True)
            outdata.fill(0)
            outdata[:len(audio)] = audio
            if len(audio) < frames:
                raise sd.CallbackStop()

        try:
            self.playback_stream = sd.OutputStream(
                samplerate=self.playback_file.samplerate,
                channels=self.playback_file.channels,
                dtype="float32",
                callback=callback,
                finished_callback=self._close_playback_file,
            )
            self.playback_stream.start()
        except sd.PortAudioError as exc:
            self.playback_stream = None
            self._close_playback_file()
            raise RecorderError(f"Audio output device error: {exc}") from exc

    def seek_playback(self, frame):
        """Move the active playback position to a frame."""
        with self._playback_lock:
            if self.playback_file is None:
                return 0

            frame = max(0, min(int(frame), self.playback_file.frames))
            self.playback_file.seek(frame)
            return frame
    
    def get_playback_frame(self):
        """Return the current playback position in frames."""
        with self._playback_lock:
            if self.playback_file is None:
                return 0
            frame = self.playback_file.tell()
            if self.playback_stream is not None:
                latency_seconds = self.playback_stream.latency
                latency_frames = int(
                    latency_seconds * self.playback_file.samplerate
                )
                frame -= latency_frames

            return max(0, frame)


    def stop_playback(self):
        """Stop playback if it is currently active."""
        stream = self.playback_stream
        self.playback_stream = None
        if stream is not None:
            stream.stop()
            stream.close()
        self._close_playback_file()

    def discard(self):
        """Stop any active work and delete this recorder's temporary WAV."""
        self.capture_enabled = False
        if self.recording:
            self.stop()
        self._close_input_stream()
        self.stop_playback()
        if self.temp_path is not None:
            self.temp_path.unlink(missing_ok=True)
            self.temp_path = None

    def _open_writer(self, mode):
        self.audio_queue = queue.Queue(maxsize=100)
        self.writer_thread = threading.Thread(
            target=self._write_blocks, args=(mode,), daemon=True
        )
        self.writer_thread.start()

    def _write_blocks(self, mode):
        # A new WAV needs metadata; an existing WAV already has that metadata.
        if mode == "w":
            wav_context = sf.SoundFile(
                str(self.temp_path), mode="w", samplerate=self.sample_rate,
                channels=self.channels, format="WAV", subtype="PCM_16",
            )
        else:
            wav_context = sf.SoundFile(str(self.temp_path), mode="r+")

        with wav_context as wav:
            if mode == "r+":
                wav.seek(0, sf.SEEK_END)
            while True:
                block = self.audio_queue.get()
                if block is None:
                    wav.flush()
                    break
                wav.write(block)

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            print("Audio input status:", status)
        if not self.capture_enabled or self.audio_queue is None:
            return
        try:
            self.audio_queue.put_nowait(indata.copy())  # so what happens here is instead of writing the audio block directly to a file, we put it into a queue. This allows audio callback to return quickly back to the audio stream and not wait for audio to write to the wav file.
        except queue.Full:
            print("Input queue full; audio block dropped")

    def _open_input_stream(self):
        try:
            self.stream = sd.InputStream(
                samplerate=self.sample_rate,
                device=self.device,
                channels=self.channels,
                blocksize=BLOCK_SIZE,
                dtype="float32",
                callback=self._audio_callback,
            )
            self.stream.start()
        except sd.PortAudioError as exc:
            self.stream = None
            raise RecorderError(f"Microphone error: {exc}") from exc

    def _close_input_stream(self):
        self.capture_enabled = False
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def _close_writer(self):
        if self.writer_thread is not None:
            self.audio_queue.put(None)
            self.writer_thread.join()
            self.writer_thread = None
            self.audio_queue = None

    def _close_playback_file(self):
        with self._playback_lock:
            if self.playback_file is not None:
                self.playback_file.close()
                self.playback_file = None

def get_input_devices():
    available = []
    for index, device in enumerate(sd.query_devices()):
        max_channels = int(device["max_input_channels"])
        if max_channels < 1:
            continue

        samplerate = int(device["default_samplerate"])
        try:
            sd.check_input_settings(
                device=index,
                channels=1,
                samplerate=samplerate,
            )
            # Format checks alone can pass for devices that cannot actually
            # be opened. Starting a short-lived stream filters those out.
            with sd.InputStream(
                device=index,
                channels=1,
                samplerate=samplerate,
                blocksize=0,
            ):
                pass
        except (sd.PortAudioError, ValueError):
            continue
        available.append((index, device))
    return available
