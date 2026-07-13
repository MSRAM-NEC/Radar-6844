"""
frame_parser.py — TI mmWave Frame Header & TLV Parser

This module synchronizes to the TI mmWave binary telemetry stream,
parses the 40-byte frame header, and extracts all TLV payloads from
each frame.

Binary Frame Structure (IWRL6844 L-SDK, 40-byte header):
  ┌──────────────────────────────────────────────────────────┐
  │  Magic Word           8 bytes   (uint16[4])              │
  │  Version              4 bytes   (uint32)                 │
  │  Total Packet Length   4 bytes   (uint32)                │
  │  Platform             4 bytes   (uint32)                 │
  │  Frame Number         4 bytes   (uint32)                 │
  │  Time CPU Cycles      4 bytes   (uint32)                 │
  │  Num Detected Objects  4 bytes   (uint16[2])             │
  │  Num TLVs             4 bytes   (uint32)                 │
  │  Subframe Number      4 bytes   (uint32)                 │
  ├──────────────────────────────────────────────────────────┤
  │  TLV 0: Type(4) + Length(4) + Payload(Length)            │
  │  TLV 1: Type(4) + Length(4) + Payload(Length)            │
  │  ...                                                     │
  │  TLV N-1                                                 │
  ├──────────────────────────────────────────────────────────┤
  │  Padding to 32-byte boundary                             │
  └──────────────────────────────────────────────────────────┘

Magic Word:
  The firmware initializes it as uint16[4] = {0x0102, 0x0304, 0x0506, 0x0708}.
  In little-endian byte order on the wire: 02 01 04 03 06 05 08 07.
"""

import struct
import logging

logger = logging.getLogger(__name__)

# ─── Constants ──────────────────────────────────────────────────────────────────

# The 8-byte magic word as it appears on the wire (little-endian uint16 values).
MAGIC_WORD = b'\x02\x01\x04\x03\x06\x05\x08\x07'

# Frame header size in bytes (after and including the magic word).
HEADER_SIZE = 40

# TLV header size: 4 bytes type + 4 bytes length.
TLV_HEADER_SIZE = 8

# Maximum sane packet length to prevent buffer overflows on corrupted data.
MAX_PACKET_LENGTH = 1_000_000  # 1 MB

# struct format for the 40-byte header (little-endian):
#   4H  = magic word (4 x uint16)
#   I   = version (uint32)
#   I   = totalPacketLen (uint32)
#   I   = platform (uint32)
#   I   = frameNumber (uint32)
#   I   = timeCpuCycles (uint32)
#   2H  = numDetectedObj (uint16[2])
#   I   = numTLVs (uint32)
#   I   = subFrameNumber (uint32)
HEADER_STRUCT = struct.Struct('<4H I I I I I 2H I I')

# struct format for a TLV header: type (uint32) + length (uint32).
TLV_HEADER_STRUCT = struct.Struct('<I I')


# ─── Parser Class ───────────────────────────────────────────────────────────────

class FrameParseError(Exception):
    """Raised when a frame cannot be parsed correctly."""
    pass


class FrameParser:
    """
    Parses TI mmWave binary telemetry frames from a byte stream.

    This class maintains an internal byte buffer. Data is fed into it
    via feed(), and complete frames are extracted via parse_frame().

    Usage:
        parser = FrameParser()
        parser.feed(raw_bytes_from_uart)
        frame = parser.parse_frame()
        if frame is not None:
            # Process frame['header'] and frame['tlvs']
    """

    def __init__(self):
        self._buffer = bytearray()
        # Statistics
        self.frames_parsed = 0
        self.bytes_discarded = 0
        self.parse_errors = 0

    def feed(self, data: bytes):
        """
        Append raw bytes to the internal buffer.

        Args:
            data: Raw bytes received from the UART reader.
        """
        self._buffer.extend(data)

    def _find_magic_word(self) -> int:
        """
        Search for the magic word in the buffer.

        Returns:
            Index of the first byte of the magic word, or -1 if not found.
        """
        idx = self._buffer.find(MAGIC_WORD)
        if idx > 0:
            # Discard any bytes before the magic word (resynchronization).
            self.bytes_discarded += idx
            logger.debug("Discarding %d bytes before magic word", idx)
            del self._buffer[:idx]
            return 0
        return idx

    def parse_frame(self):
        """
        Attempt to parse one complete frame from the internal buffer.

        Returns:
            A dict with keys:
              - 'header': dict with header fields
              - 'tlvs': list of dicts with 'type' (int) and 'payload' (bytes)
            Or None if no complete frame is available yet.
        """
        # Step 1: Find the magic word.
        magic_idx = self._find_magic_word()
        if magic_idx < 0:
            # No magic word found. Keep only the last 7 bytes (partial magic word).
            if len(self._buffer) > len(MAGIC_WORD):
                discard = len(self._buffer) - len(MAGIC_WORD) + 1
                self.bytes_discarded += discard
                del self._buffer[:discard]
            return None

        # Step 2: Check if we have enough bytes for the header.
        if len(self._buffer) < HEADER_SIZE:
            return None

        # Step 3: Parse the header.
        header_bytes = bytes(self._buffer[:HEADER_SIZE])
        try:
            fields = HEADER_STRUCT.unpack(header_bytes)
        except struct.error as e:
            logger.error("Failed to unpack header: %s", e)
            self.parse_errors += 1
            # Skip past this magic word and try the next one.
            del self._buffer[:len(MAGIC_WORD)]
            return None

        header = {
            'magic_word': fields[0:4],
            'version': fields[4],
            'total_packet_length': fields[5],
            'platform': fields[6],
            'frame_number': fields[7],
            'time_cpu_cycles': fields[8],
            'num_detected_obj': fields[9],  # first uint16 of the pair
            'num_detected_obj_reserved': fields[10],  # second uint16 (always 0)
            'num_tlvs': fields[11],
            'subframe_number': fields[12],
        }

        total_packet_len = header['total_packet_length']

        # Step 4: Validate packet length.
        if total_packet_len < HEADER_SIZE or total_packet_len > MAX_PACKET_LENGTH:
            logger.warning(
                "Invalid packet length %d in frame %d — skipping",
                total_packet_len, header['frame_number']
            )
            self.parse_errors += 1
            del self._buffer[:len(MAGIC_WORD)]
            return None

        # Step 5: Check if the entire packet has been received.
        if len(self._buffer) < total_packet_len:
            return None

        # Step 6: Extract the full packet and remove it from the buffer.
        packet = bytes(self._buffer[:total_packet_len])
        del self._buffer[:total_packet_len]

        # Step 7: Parse TLVs from the packet body (after the header).
        tlvs = []
        offset = HEADER_SIZE
        num_tlvs = header['num_tlvs']

        for i in range(num_tlvs):
            # Check that we have space for the TLV header.
            if offset + TLV_HEADER_SIZE > total_packet_len:
                logger.warning(
                    "Frame %d: TLV %d/%d header overflows packet boundary (offset=%d, pktLen=%d)",
                    header['frame_number'], i + 1, num_tlvs, offset, total_packet_len
                )
                self.parse_errors += 1
                break

            # Unpack TLV header.
            try:
                tlv_type, tlv_length = TLV_HEADER_STRUCT.unpack_from(packet, offset)
            except struct.error as e:
                logger.warning("Frame %d: Failed to unpack TLV %d header: %s",
                               header['frame_number'], i + 1, e)
                self.parse_errors += 1
                break

            offset += TLV_HEADER_SIZE

            # Check that the TLV payload fits within the packet.
            if offset + tlv_length > total_packet_len:
                logger.warning(
                    "Frame %d: TLV %d (type=%d) payload overflows packet "
                    "(offset=%d, tlvLen=%d, pktLen=%d)",
                    header['frame_number'], i + 1, tlv_type,
                    offset, tlv_length, total_packet_len
                )
                self.parse_errors += 1
                break

            # Extract the TLV payload.
            tlv_payload = packet[offset:offset + tlv_length]
            tlvs.append({
                'type': tlv_type,
                'length': tlv_length,
                'payload': tlv_payload,
            })

            offset += tlv_length

        self.frames_parsed += 1
        return {
            'header': header,
            'tlvs': tlvs,
        }

    def reset(self):
        """Clear the internal buffer and reset statistics."""
        self._buffer.clear()
        self.frames_parsed = 0
        self.bytes_discarded = 0
        self.parse_errors = 0
