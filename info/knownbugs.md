Play button can never stop playback:
In play_recording(), if recorder.paused or recorder.recording == False: is always True once a recording is stopped. Clicking Play a second time restarts playback from the beginning instead of stopping it, and playback_button never switches its text to "Stop". You need an is_playing flag (and to check if recorder.playback_file is None when playback reaches the end of the file naturally) plus a try...except RecorderError block around recorder.play_from().

Channel button can be toggled mid-recording:
If you pause a mono recording, click Channel: Mono to switch to stereo, and click Resume, Recorder appends to a WAV file whose header is already locked to 1 channel. Disable channel_button in start_recording() and re-enable it in stop_recording() and discard_recording().

Pause button text on Stop:
If you pause (pause_button reads "Resume") and then click Stop, pause_button is disabled while still saying "Resume". Add pause_button.setText("Pause") inside stop_recording().

Window close cleanup:app.aboutToQuit.connect(recorder.discard) isn't connected yet, so closing the window with the X button leaves the temp .wav file on disk.
Audio output status: output underflow
