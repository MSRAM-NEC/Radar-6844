"""
csv_logger.py — Thread-Safe CSV Logger for Radar Point Cloud Data

This module writes decoded point cloud data to a CSV file.
Each detected point occupies one row. If a frame contains multiple
points, each gets its own row with the same timestamp and frame number.

CSV Columns:
  timestamp       — ISO-8601 timestamp when the frame was received
  frame_number    — Monotonically increasing frame counter from the radar
  point_index     — Index of the point within the frame (0-based)
  x               — Cartesian X coordinate in meters
  y               — Cartesian Y coordinate in meters
  z               — Cartesian Z coordinate in meters
  doppler         — Doppler velocity in m/s
  range_m         — Range (distance) in meters
  snr             — Signal-to-Noise Ratio (linear scale)
  elevation_rad   — Elevation angle in radians
  azimuth_rad     — Azimuth angle in radians

Features:
  - Thread-safe writing via a lock.
  - Periodic flushing to disk to prevent data loss on crash.
  - Configurable flush interval.
"""

import csv
import threading
import time
import logging
import os

logger = logging.getLogger(__name__)

# Column headers for the CSV file.
CSV_COLUMNS = [
    "timestamp",
    "frame_number",
    "point_index",
    "x",
    "y",
    "z",
    "doppler",
    "range_m",
    "snr",
    "elevation_rad",
    "azimuth_rad",
]


class CSVLogger:
    """
    Thread-safe CSV logger for radar point cloud data.

    Args:
        output_path (str): Path to the output CSV file.
        flush_interval (float): Seconds between forced disk flushes (default: 5.0).
    """

    def __init__(self, output_path: str, flush_interval: float = 5.0):
        self.output_path = output_path
        self.flush_interval = flush_interval

        self._lock = threading.Lock()
        self._file = None
        self._writer = None
        self._last_flush_time = time.time()
        self._rows_written = 0

    def open(self):
        """Open the CSV file and write the header row."""
        logger.info("Opening CSV log file: %s", self.output_path)
        self._file = open(self.output_path, "w", newline="", buffering=1)
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_COLUMNS)
        self._writer.writeheader()
        self._file.flush()
        self._last_flush_time = time.time()
        logger.info("CSV log file created with columns: %s", CSV_COLUMNS)

    def close(self):
        """Flush remaining data and close the CSV file."""
        if self._file:
            self._file.flush()
            os.fsync(self._file.fileno())
            self._file.close()
            self._file = None
            logger.info("CSV log file closed. Total rows written: %d", self._rows_written)

    def log_points(self, timestamp: str, frame_number: int, points: list):
        """
        Write a list of decoded points to the CSV file.

        Each point is a dict with keys matching the CSV columns
        (except timestamp, frame_number, and point_index, which are
        filled in here).

        Args:
            timestamp: ISO-8601 formatted timestamp string.
            frame_number: The frame number from the radar header.
            points: List of dicts, each containing:
                    x, y, z, doppler, range_m, snr, elevation_rad, azimuth_rad
        """
        if not self._writer:
            logger.error("CSV logger is not open — call open() first")
            return

        with self._lock:
            for idx, pt in enumerate(points):
                row = {
                    "timestamp": timestamp,
                    "frame_number": frame_number,
                    "point_index": idx,
                    "x": f"{pt['x']:.6f}",
                    "y": f"{pt['y']:.6f}",
                    "z": f"{pt['z']:.6f}",
                    "doppler": f"{pt['doppler']:.4f}",
                    "range_m": f"{pt['range_m']:.4f}",
                    "snr": f"{pt['snr']:.4f}",
                    "elevation_rad": f"{pt['elevation_rad']:.6f}",
                    "azimuth_rad": f"{pt['azimuth_rad']:.6f}",
                }
                self._writer.writerow(row)
                self._rows_written += 1

            # Periodic flush to disk.
            now = time.time()
            if now - self._last_flush_time >= self.flush_interval:
                self._file.flush()
                os.fsync(self._file.fileno())
                self._last_flush_time = now
                logger.debug("CSV flushed to disk (total rows: %d)", self._rows_written)

    @property
    def rows_written(self) -> int:
        return self._rows_written

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
