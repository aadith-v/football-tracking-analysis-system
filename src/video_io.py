"""Video acquisition (threaded reader) and normal-speed video export utilities."""

from queue import Full, Queue
import threading
import cv2


class VideoFrameReader:
    """Reads video frames in a background thread so CPU decode overlaps GPU inference.

    Uses a bounded queue and never drops frames.
    """

    def __init__(self, video_path: str, queue_size: int = 8):
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Could not open video file: {video_path}")

        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self._queue: Queue = Queue(maxsize=max(2, queue_size))
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._started = False

    def start(self):
        """Start the background decoding thread."""
        if not self._started:
            self._started = True
            self._thread.start()
        return self

    def _reader_loop(self):
        while not self._stop_event.is_set():
            ok, frame = self.cap.read()
            if not ok:
                self._queue.put((False, None))
                break
            while not self._stop_event.is_set():
                try:
                    self._queue.put((True, frame), timeout=0.1)
                    break
                except Full:
                    continue

    def read(self):
        """Return (success, frame) in exact sequential frame order."""
        if not self._started:
            return self.cap.read()
        return self._queue.get()

    def release(self):
        """Stop the reader thread and release the underlying VideoCapture."""
        self._stop_event.set()
        if self._started and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.cap.release()


class VideoExporter:
    """Exports processed frames asynchronously at the source video's intended FPS and resolution.

    Note: OpenCV VideoWriter writes video streams only and does not preserve audio tracks.
    """

    def __init__(
        self,
        output_path: str,
        fps: float,
        frame_size: tuple[int, int],
        export_size: tuple[int, int] | None = None,
        queue_size: int = 8,
    ):
        self.output_path = output_path
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.target_size = export_size if export_size is not None else frame_size

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(
            output_path, fourcc, self.fps, self.target_size
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for: {output_path}")

        self._queue: Queue = Queue(maxsize=max(2, queue_size))
        self._sentinel = object()
        self._thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._thread.start()

    def _writer_loop(self):
        while True:
            item = self._queue.get()
            if item is self._sentinel:
                self._queue.task_done()
                break
            frame = item
            h, w = frame.shape[:2]
            if (w, h) != self.target_size:
                frame = cv2.resize(frame, self.target_size, interpolation=cv2.INTER_LINEAR)
            self.writer.write(frame)
            self._queue.task_done()

    def write(self, frame):
        """Queue one frame for background encoding without dropping frames."""
        self._queue.put(frame)

    def release(self):
        """Flush all queued frames and close the output video file."""
        self._queue.put(self._sentinel)
        self._thread.join()
        self.writer.release()
