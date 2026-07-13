"""
config_sender.py — TI IWRL6844 EVM Radar Configuration Sender

This module reads a TI mmWave radar configuration (.cfg) file and sends
each command to the radar's CLI UART port in the correct sequence.

Protocol:
  - The CLI UART operates at 115200 baud (8N1) by default.
  - Each configuration line is sent terminated with '\\n'.
  - After each command, the firmware echoes the command back and responds
    with "Done" on success or prints an error message.
  - We wait for the "Done" acknowledgment before sending the next command.
  - Lines starting with '%' are comments and are skipped.
  - Empty/whitespace-only lines are skipped.
  - The last command in the .cfg is typically "sensorStart", which begins
    radar operation and starts transmitting data frames on the Data UART.
"""

import serial
import time
import logging

logger = logging.getLogger(__name__)


class ConfigSenderError(Exception):
    """Raised when a configuration command fails or times out."""
    pass


class ConfigSender:
    """
    Sends radar configuration commands over the CLI UART port.

    Args:
        cli_port (str): Serial port path (e.g. '/dev/ttyACM0' or 'COM3').
        cli_baud (int): Baud rate for the CLI UART (default: 115200).
        timeout (float): Per-command response timeout in seconds (default: 5.0).
        max_retries (int): Number of retries per command on timeout (default: 2).
    """

    # Expected acknowledgment substring from the firmware after a successful command.
    ACK_DONE = "Done"
    # Error indicator from the firmware.
    ACK_ERROR = "Error"

    def __init__(self, cli_port: str, cli_baud: int = 115200,
                 timeout: float = 5.0, max_retries: int = 2):
        self.cli_port = cli_port
        self.cli_baud = cli_baud
        self.timeout = timeout
        self.max_retries = max_retries
        self._serial = None

    def open(self):
        """Open the CLI serial port."""
        logger.info("Opening CLI UART port %s at %d baud", self.cli_port, self.cli_baud)
        self._serial = serial.Serial(
            port=self.cli_port,
            baudrate=self.cli_baud,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=self.timeout
        )
        # Flush any stale data in the buffers.
        self._serial.reset_input_buffer()
        self._serial.reset_output_buffer()
        # Give the UART a moment to stabilize after opening.
        time.sleep(0.1)
        logger.info("CLI UART port opened successfully")

    def close(self):
        """Close the CLI serial port."""
        if self._serial and self._serial.is_open:
            self._serial.close()
            logger.info("CLI UART port closed")

    def _read_response(self) -> str:
        """
        Read the firmware's response until the prompt or timeout.

        Returns the accumulated response string.
        """
        response = ""
        deadline = time.time() + self.timeout
        last_char_time = time.time()
        
        while time.time() < deadline:
            if self._serial.in_waiting > 0:
                chunk = self._serial.read(self._serial.in_waiting)
                response += chunk.decode("ascii", errors="replace")
                last_char_time = time.time()
                
                # Prompt markers for mmWave CLI (usually "mmwDemo:/>" or "awrl68xx:/>")
                if "/>" in response or response.strip().endswith(">"):
                    # Wait a tiny bit to make sure no trailing characters are in flight
                    time.sleep(0.02)
                    if self._serial.in_waiting == 0:
                        break
            else:
                # If we have Done/Error/prompt and no new data for 50ms, we can stop
                if ("Done" in response or "Error" in response or "/>" in response) and (time.time() - last_char_time > 0.05):
                    break
                time.sleep(0.01)
        return response

    def _send_command(self, command: str) -> str:
        """
        Send a single CLI command and wait for acknowledgment.

        Args:
            command: The command string (without trailing newline).

        Returns:
            The firmware's response string.

        Raises:
            ConfigSenderError: If the command fails or times out after retries.
        """
        for attempt in range(1, self.max_retries + 1):
            # Clear any leftover data from a previous response.
            self._serial.reset_input_buffer()

            # Send the command with a newline terminator.
            cmd_bytes = (command + "\n").encode("ascii")
            self._serial.write(cmd_bytes)
            self._serial.flush()
            logger.debug("Sent command (attempt %d/%d): %s", attempt, self.max_retries, command)

            # Read the response.
            response = self._read_response()
            logger.info("Command response: %s", response.strip().replace("\n", " | ").replace("\r", ""))

            # Accept both "Done" and prompt termination for unrecognized/unimplemented commands
            if self.ACK_DONE in response or "/>" in response:
                return response
            elif self.ACK_ERROR in response:
                raise ConfigSenderError(
                    f"Firmware returned error for command '{command}': {response.strip()}"
                )
            else:
                # Timeout — no Done or Error or prompt received.
                logger.warning(
                    "Timeout waiting for ack on command '%s' (attempt %d/%d). Response so far: '%s'",
                    command, attempt, self.max_retries, response.strip()
                )
                if attempt < self.max_retries:
                    time.sleep(0.5)

        raise ConfigSenderError(
            f"Command '{command}' timed out after {self.max_retries} attempts. "
            f"Last response: '{response.strip()}'"
        )

    @staticmethod
    def parse_cfg_file(cfg_path: str) -> list:
        """
        Parse a TI mmWave .cfg file and return a list of command strings.

        Rules:
          - Lines starting with '%' are comments → skipped.
          - Empty or whitespace-only lines → skipped.
          - Leading/trailing whitespace is stripped from each command.

        Args:
            cfg_path: Path to the .cfg file.

        Returns:
            List of command strings in order.
        """
        commands = []
        with open(cfg_path, "r") as f:
            for line in f:
                stripped = line.strip()
                # Skip empty lines and comment lines.
                if not stripped or stripped.startswith("%"):
                    continue
                commands.append(stripped)
        logger.info("Parsed %d commands from %s", len(commands), cfg_path)
        return commands

    def send_config(self, cfg_path: str):
        """
        Read a .cfg file and send all commands to the radar.

        This is the main entry point. It opens the port (if not already open),
        parses the configuration file, and sends each command in sequence,
        waiting for acknowledgment after each one.

        Args:
            cfg_path: Path to the radar configuration file.

        Raises:
            ConfigSenderError: If any command fails.
        """
        commands = self.parse_cfg_file(cfg_path)

        if self._serial is None or not self._serial.is_open:
            self.open()

        logger.info("Sending %d configuration commands to radar...", len(commands))
        for i, cmd in enumerate(commands):
            logger.info("[%d/%d] Sending: %s", i + 1, len(commands), cmd)
            self._send_command(cmd)
            # Small inter-command delay to give the firmware time to process.
            time.sleep(0.1)

        logger.info("All %d configuration commands sent successfully", len(commands))

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
