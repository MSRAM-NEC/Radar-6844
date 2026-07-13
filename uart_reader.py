"""
uart_reader.py — TI IWRL6844 EVM Data UART Binary Reader

This module continuously reads raw binary data from the radar's Data UART
port in a background thread and stores it in an internal buffer. It provides
a thread-safe read() method for consumers (e.g. the frame parser).

Key features:
  - Background reading thread for non-blocking data acquisition.
  - Automatic reconnection on serial port errors.
  - Thread-safe buffer access using a threading lock.
  - Configurable read chunk size and reconnection delay.

Data UART Protocol:
  - The IWRL6844 CPD firmware transmits binary telemetry frames at 921600 baud.
  - Each frame starts with a magic word, followed by a 40-byte header,
    then TLV payloads, and optional padding to a 32-byte boundary.
"""

import serial
import threading
import time
import logging

logger = logging.getLogger(__name__)


class UARTReader:
    """
    Background serial reader for the radar Data UART port.

    Continuously reads binary data from the serial port in a background
    thread and stores it in an internal byte buffer. The frame parser
    can consume data via the read() method.

    Args:
        data_port (str): Serial port path (e.g. '/dev/ttyACM1' or 'COM4').
        data_baud (int): Baud rate for the Data UART (default: 921600).
        read_chunk_size (int): Number of bytes to read per serial.read() call.
        reconnect_delay (float): Seconds to wait before reconnecting on error.
    """

    def __init__(self, data_port: str, data_baud: int = 921600,
                 read_chunk_size: int = 4096, reconnect_delay: float = 2.0):
        self.data_port = data_port
        self.data_baud = data_baud
        self.read_chunk_size = read_chunk_size
        self.reconnect_delay = reconnect_delay

        # Internal byte buffer and lock for thread-safe access.
        self._buffer = bytearray()
        self._lock = threading.Lock()

        # Serial port handle.
        self._serial = None

        # Background reader thread control.
        self._running = False
        self._thread = None

        # Statistics.
        self.bytes_received = 0
        self.reconnect_count = 0

    def _open_port(self):
        """Open (or reopen) the serial port."""
        if self._serial and self._serial.is_open:
            try:
                self._serial.close()
            except Exception:
                pass

        logger.info("Opening Data UART port %s at %d baud", self.data_port, self.data_baud)
        self._serial = serial.Serial(
            port=self.data_port,
            baudrate=self.data_baud,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=0.1  # Short timeout for non-blocking reads in the background loop.
        )
        self._serial.reset_input_buffer()
        logger.info("Data UART port opened successfully")

    def _reader_loop(self):
        """
        Background thread loop that continuously reads from the serial port.

        On serial errors, it attempts to reconnect after a delay.
        """
        while self._running:
            try:
                if self._serial is None or not self._serial.is_open:
                    self._open_port()

                # Read a chunk of raw bytes from the serial port.
                data = self._serial.read(self.read_chunk_size)
                if data:
                    with self._lock:
                        self._buffer.extend(data)
                    self.bytes_received += len(data)

            except serial.SerialException as e:
                logger.error("Serial error on Data UART: %s", e)
                self.reconnect_count += 1
                logger.info("Attempting reconnection in %.1f seconds (reconnect #%d)...",
                            self.reconnect_delay, self.reconnect_count)
                time.sleep(self.reconnect_delay)
                try:
                    self._open_port()
                except Exception as e2:
                    logger.error("Reconnection failed: %s", e2)

            except Exception as e:
                logger.error("Unexpected error in reader thread: %s", e)
                time.sleep(0.1)

    def start(self, initial_retry_timeout: float = 15.0):
        """
        Start the background reader thread and open the port.

        The Data UART port may not appear until after the radar's
        sensorStart command is issued, so this method retries opening
        the port for up to initial_retry_timeout seconds before giving up.

        Args:
            initial_retry_timeout: Max seconds to wait for the port to appear.
        """
        deadline = time.time() + initial_retry_timeout
        while True:
            try:
                self._open_port()
                break
            except serial.SerialException as e:
                if time.time() >= deadline:
                    raise serial.SerialException(
                        f"Data UART port {self.data_port} not available after "
                        f"{initial_retry_timeout:.0f}s: {e}"
                    )
                logger.info("Waiting for Data UART port %s to appear... (%s)",
                            self.data_port, e)
                time.sleep(1.0)

        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True, name="UARTReader")
        self._thread.start()
        logger.info("UART reader background thread started")

    def stop(self):
        """Stop the background reader thread and close the port."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._serial and self._serial.is_open:
            self._serial.close()
        logger.info("UART reader stopped")

    def read(self, num_bytes: int) -> bytes:
        """
        Read up to num_bytes from the internal buffer.

        This method is thread-safe. If fewer bytes are available,
        it returns whatever is available (which may be empty).

        Args:
            num_bytes: Maximum number of bytes to read.

        Returns:
            A bytes object containing the requested data.
        """
        with self._lock:
            available = min(num_bytes, len(self._buffer))
            data = bytes(self._buffer[:available])
            del self._buffer[:available]
        return data

    def read_exact(self, num_bytes: int, timeout: float = 5.0) -> bytes:
        """
        Read exactly num_bytes from the internal buffer, blocking until
        enough data is available or the timeout expires.

        Args:
            num_bytes: Exact number of bytes to read.
            timeout: Maximum time to wait in seconds.

        Returns:
            A bytes object of exactly num_bytes.

        Raises:
            TimeoutError: If the timeout expires before enough data arrives.
        """
        deadline = time.time() + timeout
        result = bytearray()
        while len(result) < num_bytes:
            remaining = num_bytes - len(result)
            chunk = self.read(remaining)
            if chunk:
                result.extend(chunk)
            else:
                if time.time() > deadline:
                    raise TimeoutError(
                        f"Timed out waiting for {num_bytes} bytes "
                        f"(got {len(result)} in {timeout:.1f}s)"
                    )
                time.sleep(0.001)
        return bytes(result)

    def peek(self, num_bytes: int) -> bytes:
        """
        Peek at the first num_bytes in the buffer without consuming them.

        Args:
            num_bytes: Number of bytes to peek at.

        Returns:
            A bytes object (may be shorter than num_bytes if buffer is small).
        """
        with self._lock:
            available = min(num_bytes, len(self._buffer))
            return bytes(self._buffer[:available])

    def available(self) -> int:
        """Return the number of bytes currently in the buffer."""
        with self._lock:
            return len(self._buffer)

    def discard(self, num_bytes: int):
        """Discard num_bytes from the front of the buffer."""
        with self._lock:
            to_discard = min(num_bytes, len(self._buffer))
            del self._buffer[:to_discard]

    def clear_buffer(self):
        """Clear all buffered bytes."""
        with self._lock:
            self._buffer.clear()

    @property
    def is_running(self) -> bool:
        return self._running

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False
