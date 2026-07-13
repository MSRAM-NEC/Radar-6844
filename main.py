"""
main.py — TI IWRL6844 EVM CPD Telemetry Logger

Main entry point that orchestrates the complete workflow:
  1. Parse command-line arguments.
  2. Send the radar configuration (.cfg) over the CLI UART.
  3. Open the Data UART and start receiving binary telemetry.
  4. Parse frames, decode point clouds, and log to CSV.
  5. Display live statistics (FPS, points, dropped frames, errors).

Usage:
  python3 main.py --cli-port /dev/ttyACM0 --data-port /dev/ttyACM1 \\
                   --config cpd.cfg --output output.csv

  On Windows:
  python main.py --cli-port COM3 --data-port COM4 \\
                 --config cpd.cfg --output output.csv
"""

import argparse
import os
import re
import signal
import sys
import time
import logging
from datetime import datetime

from config_sender import ConfigSender, ConfigSenderError
from uart_reader import UARTReader
from frame_parser import FrameParser
from point_cloud_parser import parse_point_cloud, TLV_TYPE_POINT_CLOUD
from csv_logger import CSVLogger

# ─── Logging Setup ──────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


# ─── Statistics ─────────────────────────────────────────────────────────────────

class LiveStats:
    """Tracks and displays live processing statistics."""

    def __init__(self):
        self.frames_received = 0
        self.total_points = 0
        self.last_frame_number = -1
        self.dropped_frames = 0
        self.parse_errors = 0
        self.start_time = time.time()
        self._fps_window_start = time.time()
        self._fps_frame_count = 0

    def update(self, frame_number: int, num_points: int):
        """Update statistics with a new frame."""
        self.frames_received += 1
        self.total_points += num_points
        self._fps_frame_count += 1

        # Detect dropped frames (gaps in frame numbers).
        if self.last_frame_number >= 0:
            expected = self.last_frame_number + 1
            if frame_number > expected:
                gap = frame_number - expected
                self.dropped_frames += gap
        self.last_frame_number = frame_number

    def get_fps(self) -> float:
        """Calculate frames per second over the recent window."""
        now = time.time()
        elapsed = now - self._fps_window_start
        if elapsed > 0:
            fps = self._fps_frame_count / elapsed
        else:
            fps = 0.0
        # Reset the window every 2 seconds.
        if elapsed >= 2.0:
            self._fps_window_start = now
            self._fps_frame_count = 0
        return fps

    def display(self):
        """Print a one-line status update."""
        fps = self.get_fps()
        elapsed = time.time() - self.start_time
        print(
            f"\r[{elapsed:7.1f}s] "
            f"Frame: {self.last_frame_number:>6d} | "
            f"Points: {self.total_points:>8d} | "
            f"FPS: {fps:5.1f} | "
            f"Dropped: {self.dropped_frames:>4d} | "
            f"Errors: {self.parse_errors:>4d}",
            end="", flush=True
        )


# ─── Signal Handling ────────────────────────────────────────────────────────────

_stop_recording_requested = False
_force_exit_requested = False
_in_recording = False

def _signal_handler(sig, frame):
    global _stop_recording_requested, _force_exit_requested, _in_recording
    if _in_recording:
        if _stop_recording_requested:
            _force_exit_requested = True
            print("\n\n[!] Forced shutdown requested. Exiting...")
        else:
            _stop_recording_requested = True
            print("\n\n[!] Stopping current recording sample...")
    else:
        _force_exit_requested = True
        raise KeyboardInterrupt


def get_next_default_filename(prev_filename: str, session_num: int) -> str:
    """Compute the next default filename by incrementing any trailing number."""
    if not prev_filename:
        return f"dataset_sample_{session_num:03d}.csv"

    base, ext = os.path.splitext(prev_filename)
    if not ext:
        ext = ".csv"

    # Try to match trailing numbers like _1, _01, 1, 001
    match = re.search(r"(\d+)$", base)
    if match:
        num_str = match.group(1)
        next_num = int(num_str) + 1
        padded = f"{next_num:0{len(num_str)}d}"
        new_base = base[:match.start(1)] + padded
        return new_base + ext
    else:
        return f"{base}_{session_num}{ext}"


# ─── Main Function ──────────────────────────────────────────────────────────────

def main():
    global _stop_recording_requested, _force_exit_requested, _in_recording

    # ── Parse arguments ──────────────────────────────────────────────────────
    parser = argparse.ArgumentParser(
        description="TI IWRL6844 EVM CPD Telemetry Logger — "
                    "Configure, receive, decode, and log radar point cloud data."
    )
    parser.add_argument("--cli-port", required=True,
                        help="CLI UART serial port (e.g. /dev/ttyACM0 or COM3)")
    parser.add_argument("--data-port", required=True,
                        help="Data UART serial port (e.g. /dev/ttyACM1 or COM4)")
    parser.add_argument("--config", required=True,
                        help="Path to the radar configuration .cfg file")
    parser.add_argument("--output", "-o", default=None,
                        help="Initial output CSV file path. If not provided, you will be prompted interactively.")
    parser.add_argument("--single-shot", "-s", action="store_true",
                        help="Exit after recording a single dataset file instead of prompting for the next sample.")
    parser.add_argument("--cli-baud", type=int, default=115200,
                        help="CLI UART baud rate (default: 115200)")
    parser.add_argument("--data-baud", type=int, default=921600,
                        help="Data UART baud rate (default: 921600)")
    parser.add_argument("--skip-config", action="store_true",
                        help="Skip sending configuration (assume radar is already running)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable verbose/debug logging")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Register signal handler for graceful sample stop / shutdown.
    signal.signal(signal.SIGINT, _signal_handler)

    # ── Step 1: Send radar configuration ─────────────────────────────────────
    if not args.skip_config:
        logger.info("=" * 60)
        logger.info("STEP 1: Sending radar configuration")
        logger.info("=" * 60)
        try:
            with ConfigSender(args.cli_port, args.cli_baud) as sender:
                sender.send_config(args.config)
            logger.info("Radar configuration applied successfully!")
        except ConfigSenderError as e:
            logger.error("Configuration failed: %s", e)
            sys.exit(1)
        except Exception as e:
            logger.error("Unexpected error during configuration: %s", e)
            sys.exit(1)

        logger.info("Waiting for radar to start and Data UART to appear...")
        time.sleep(2.0)
    else:
        logger.info("Skipping configuration (--skip-config flag set)")

    # ── Step 2: Start data acquisition & dataset collection session loop ─────
    logger.info("=" * 60)
    logger.info("STEP 2: Starting dataset acquisition session loop")
    logger.info("=" * 60)

    uart_reader = UARTReader(args.data_port, args.data_baud)
    frame_parser = FrameParser()

    try:
        uart_reader.start()

        dataset_dir = "/home/msram/Downloads/Radar-6844/Dataset"
        os.makedirs(dataset_dir, exist_ok=True)

        session_count = 0
        current_filename = args.output

        while not _force_exit_requested:
            session_count += 1

            # Determine default filename for prompt
            if session_count == 1 and current_filename:
                default_name = current_filename
            elif session_count == 1:
                default_name = "dataset_sample_001.csv"
            else:
                default_name = get_next_default_filename(current_filename, session_count)

            prompt_default = os.path.basename(default_name)

            print("\n" + "=" * 60)
            print(f"  DATASET COLLECTION — SAMPLE #{session_count}")
            print("=" * 60)

            # Prompt for filename
            try:
                user_input = input(f"Enter output CSV filename [default: {prompt_default}]: ").strip()
                if not user_input:
                    target_file = prompt_default
                else:
                    target_file = user_input
                    if not target_file.endswith(".csv"):
                        target_file += ".csv"
            except (KeyboardInterrupt, EOFError):
                print("\nCollection aborted by user.")
                break

            if not os.path.isabs(target_file):
                target_file = os.path.join(dataset_dir, os.path.basename(target_file))

            current_filename = target_file

            # Check if file exists
            if os.path.exists(current_filename):
                try:
                    ans = input(f"File '{current_filename}' already exists. Overwrite? [y/N]: ").strip().lower()
                    if ans != "y":
                        print("Skipping sample. Please choose a different filename.")
                        session_count -= 1
                        continue
                except (KeyboardInterrupt, EOFError):
                    break

            # Clear any leftover buffer from between recordings
            uart_reader.clear_buffer()
            frame_parser.reset()

            csv_log = CSVLogger(current_filename)
            stats = LiveStats()

            _stop_recording_requested = False
            _in_recording = True

            try:
                csv_log.open()
                logger.info("Listening for radar frames on %s at %d baud...",
                             args.data_port, args.data_baud)
                logger.info("Recording point cloud data to: %s", current_filename)
                logger.info("Press Ctrl+C once to stop this sample and save the file.\n")

                while not _stop_recording_requested and not _force_exit_requested:
                    raw = uart_reader.read(8192)
                    if raw:
                        frame_parser.feed(raw)

                    while True:
                        frame = frame_parser.parse_frame()
                        if frame is None:
                            break

                        header = frame['header']
                        frame_number = header['frame_number']
                        num_detected = header['num_detected_obj']
                        timestamp = datetime.now().isoformat(timespec='milliseconds')

                        points = []
                        for tlv in frame['tlvs']:
                            if tlv['type'] == TLV_TYPE_POINT_CLOUD:
                                points = parse_point_cloud(
                                    tlv['payload'],
                                    num_detected_obj=num_detected
                                )
                                break

                        if points:
                            csv_log.log_points(timestamp, frame_number, points)

                        stats.update(frame_number, len(points))
                        stats.parse_errors = frame_parser.parse_errors
                        stats.display()

                    if not raw:
                        time.sleep(0.001)

            finally:
                _in_recording = False
                print()  # Newline after live stats line
                csv_log.close()

                elapsed = time.time() - stats.start_time
                print("-" * 60)
                print(f"[✔] Sample #{session_count} Saved Successfully!")
                print(f"    File:          {current_filename}")
                print(f"    Duration:      {elapsed:.1f} s")
                print(f"    Frames Logged: {stats.frames_received}")
                print(f"    Total Points:  {stats.total_points}")
                print("-" * 60)

            if _force_exit_requested or args.single_shot:
                break

            try:
                cont = input("\nRecord another dataset sample? [Y/n]: ").strip().lower()
                if cont in ("n", "no", "q", "quit", "exit"):
                    break
            except (KeyboardInterrupt, EOFError):
                print("\nExiting dataset collection.")
                break

    except Exception as e:
        logger.error("\nFatal error during data acquisition: %s", e, exc_info=True)
    finally:
        logger.info("=" * 60)
        logger.info("Shutting down dataset collection...")
        logger.info("=" * 60)
        uart_reader.stop()
        logger.info("Done.")


if __name__ == "__main__":
    main()
