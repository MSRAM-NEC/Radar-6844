"""
test_parser.py — Unit Tests for Frame Parser & Point Cloud Decoder

This test script creates synthetic TI mmWave binary packets that mimic
the exact format produced by the IWRL6844 CPD firmware, and verifies
that frame_parser.py and point_cloud_parser.py decode them correctly.

Run:
  python3 test_parser.py
"""

import struct
import math
import sys
import os

# Add the project directory to the path so we can import our modules.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from frame_parser import FrameParser, MAGIC_WORD, HEADER_SIZE, TLV_HEADER_SIZE
from point_cloud_parser import (
    parse_point_cloud, TLV_TYPE_POINT_CLOUD,
    POINT_UNITS_SIZE, POINT_SIZE
)
from csv_logger import CSVLogger, CSV_COLUMNS


# ─── Helper: Build a synthetic mmWave frame ─────────────────────────────────────

def build_mock_frame(frame_number: int, points_data: list,
                     extra_tlvs: list = None) -> bytes:
    """
    Build a complete binary frame matching the IWRL6844 CPD firmware format.

    Args:
        frame_number: Frame number to encode in the header.
        points_data: List of tuples (elev_idx, azim_idx, dopp_idx, range_idx, snr_idx)
                     representing raw index values for each point.
        extra_tlvs: Optional list of (type, payload_bytes) for additional TLVs.

    Returns:
        Raw bytes of the complete frame, including header, TLVs, and padding.
    """
    num_points = len(points_data)
    num_tlvs = 0

    # ── Build Point Cloud TLV payload ────────────────────────────────────────
    # Point Units header (5 floats): elev, azim, doppler, range, snr units.
    elevation_unit = 0.01  # rad/index
    azimuth_unit = 0.02    # rad/index
    doppler_unit = 0.05    # m/s per index
    range_unit = 0.10      # m/index
    snr_unit = 0.50        # linear/index

    point_units = struct.pack('<5f',
        elevation_unit, azimuth_unit, doppler_unit, range_unit, snr_unit
    )

    # Pack each point: int8, int8, int16, uint16, uint16.
    points_bytes = b''
    for (elev, azim, dopp, rng, snr) in points_data:
        points_bytes += struct.pack('<bbhHH', elev, azim, dopp, rng, snr)

    pc_tlv_payload = point_units + points_bytes
    pc_tlv_length = len(pc_tlv_payload)

    # TLV header for point cloud.
    pc_tlv = struct.pack('<II', TLV_TYPE_POINT_CLOUD, pc_tlv_length) + pc_tlv_payload
    if num_points > 0:
        num_tlvs += 1

    # ── Build extra TLVs (e.g. occupancy features) ───────────────────────────
    extra_tlv_bytes = b''
    if extra_tlvs:
        for tlv_type, tlv_payload in extra_tlvs:
            extra_tlv_bytes += struct.pack('<II', tlv_type, len(tlv_payload)) + tlv_payload
            num_tlvs += 1

    # ── Calculate total packet length ────────────────────────────────────────
    body_len = HEADER_SIZE
    if num_points > 0:
        body_len += TLV_HEADER_SIZE + pc_tlv_length
    body_len += len(extra_tlv_bytes)

    # Pad to 32-byte boundary.
    SEGMENT_LEN = 32
    total_packet_len = SEGMENT_LEN * ((body_len + SEGMENT_LEN - 1) // SEGMENT_LEN)
    padding_len = total_packet_len - body_len
    padding = b'\x00' * padding_len

    # ── Build the 40-byte header ─────────────────────────────────────────────
    header = struct.pack('<4H I I I I I 2H I I',
        0x0102, 0x0304, 0x0506, 0x0708,  # Magic word (4 × uint16)
        0x04030201,                        # Version
        total_packet_len,                  # Total packet length
        0xA6432,                           # Platform
        frame_number,                      # Frame number
        0,                                 # Time CPU cycles
        num_points, 0,                     # Num detected objects (uint16[2])
        num_tlvs,                          # Num TLVs
        0,                                 # Subframe number
    )

    assert len(header) == HEADER_SIZE, f"Header size mismatch: {len(header)} != {HEADER_SIZE}"

    # ── Assemble the frame ───────────────────────────────────────────────────
    frame = header
    if num_points > 0:
        frame += pc_tlv
    frame += extra_tlv_bytes
    frame += padding

    assert len(frame) == total_packet_len, \
        f"Frame size mismatch: {len(frame)} != {total_packet_len}"

    return frame


# ─── Tests ──────────────────────────────────────────────────────────────────────

def test_magic_word_detection():
    """Test that the parser finds the magic word and discards garbage before it."""
    print("Test: Magic word detection ...", end=" ")

    parser = FrameParser()

    # Feed garbage followed by a valid frame.
    garbage = b'\xDE\xAD\xBE\xEF' * 10  # 40 bytes of garbage
    frame = build_mock_frame(frame_number=1, points_data=[(5, 10, 3, 20, 100)])
    parser.feed(garbage + frame)

    result = parser.parse_frame()
    assert result is not None, "Expected a parsed frame"
    assert result['header']['frame_number'] == 1
    assert parser.bytes_discarded == len(garbage)
    print("PASSED ✓")


def test_header_parsing():
    """Test that the header fields are parsed correctly."""
    print("Test: Header parsing ...", end=" ")

    parser = FrameParser()
    frame = build_mock_frame(frame_number=42, points_data=[(1, 2, 3, 4, 5)])
    parser.feed(frame)

    result = parser.parse_frame()
    assert result is not None
    h = result['header']
    assert h['frame_number'] == 42
    assert h['platform'] == 0xA6432
    assert h['num_detected_obj'] == 1
    assert h['num_tlvs'] >= 1
    print("PASSED ✓")


def test_point_cloud_decoding():
    """Test that point cloud TLV is correctly decoded to Cartesian coordinates."""
    print("Test: Point cloud decoding ...", end=" ")

    # Create a point with known index values.
    #   elevation_idx = 10, azimuth_idx = 5, doppler_idx = -2, range_idx = 30, snr_idx = 200
    points_data = [(10, 5, -2, 30, 200)]
    frame = build_mock_frame(frame_number=7, points_data=points_data)

    parser = FrameParser()
    parser.feed(frame)
    result = parser.parse_frame()
    assert result is not None

    # Find the point cloud TLV.
    pc_tlv = None
    for tlv in result['tlvs']:
        if tlv['type'] == TLV_TYPE_POINT_CLOUD:
            pc_tlv = tlv
            break
    assert pc_tlv is not None, "Point Cloud TLV not found"

    # Decode points.
    points = parse_point_cloud(pc_tlv['payload'], num_detected_obj=1)
    assert len(points) == 1, f"Expected 1 point, got {len(points)}"

    pt = points[0]

    # Expected physical values:
    elevation_unit, azimuth_unit, doppler_unit, range_unit, snr_unit = \
        0.01, 0.02, 0.05, 0.10, 0.50

    elev_rad = 10 * elevation_unit   # 0.1 rad
    azim_rad = 5 * azimuth_unit      # 0.1 rad
    doppler = -2 * doppler_unit      # -0.1 m/s
    range_m = 30 * range_unit        # 3.0 m
    snr = 200 * snr_unit             # 100.0

    expected_x = range_m * math.cos(elev_rad) * math.sin(azim_rad)
    expected_y = range_m * math.cos(elev_rad) * math.cos(azim_rad)
    expected_z = range_m * math.sin(elev_rad)

    assert abs(pt['x'] - expected_x) < 1e-6, f"X mismatch: {pt['x']} != {expected_x}"
    assert abs(pt['y'] - expected_y) < 1e-6, f"Y mismatch: {pt['y']} != {expected_y}"
    assert abs(pt['z'] - expected_z) < 1e-6, f"Z mismatch: {pt['z']} != {expected_z}"
    assert abs(pt['doppler'] - doppler) < 1e-6, f"Doppler mismatch"
    assert abs(pt['range_m'] - range_m) < 1e-6, f"Range mismatch"
    assert abs(pt['snr'] - snr) < 1e-6, f"SNR mismatch"
    assert abs(pt['elevation_rad'] - elev_rad) < 1e-6, f"Elevation mismatch"
    assert abs(pt['azimuth_rad'] - azim_rad) < 1e-6, f"Azimuth mismatch"

    print("PASSED ✓")


def test_multiple_points():
    """Test decoding a frame with multiple detected points."""
    print("Test: Multiple points ...", end=" ")

    points_data = [
        (5,  10,   3,  20,  100),
        (-3, -7,   0,  50,  300),
        (0,   0, -15, 100, 1000),
    ]

    frame = build_mock_frame(frame_number=99, points_data=points_data)
    parser = FrameParser()
    parser.feed(frame)
    result = parser.parse_frame()
    assert result is not None
    assert result['header']['num_detected_obj'] == 3

    pc_tlv = None
    for tlv in result['tlvs']:
        if tlv['type'] == TLV_TYPE_POINT_CLOUD:
            pc_tlv = tlv
            break
    assert pc_tlv is not None

    points = parse_point_cloud(pc_tlv['payload'], num_detected_obj=3)
    assert len(points) == 3, f"Expected 3 points, got {len(points)}"

    # Verify each point has all required fields.
    required_keys = {'x', 'y', 'z', 'doppler', 'range_m', 'snr', 'elevation_rad', 'azimuth_rad'}
    for i, pt in enumerate(points):
        assert required_keys.issubset(pt.keys()), \
            f"Point {i} missing keys: {required_keys - pt.keys()}"

    print("PASSED ✓")


def test_zero_points_frame():
    """Test handling a frame with zero detected points (no point cloud TLV)."""
    print("Test: Zero points frame ...", end=" ")

    frame = build_mock_frame(frame_number=10, points_data=[])
    parser = FrameParser()
    parser.feed(frame)
    result = parser.parse_frame()
    assert result is not None
    assert result['header']['num_detected_obj'] == 0

    # No Point Cloud TLV should be present.
    pc_found = any(tlv['type'] == TLV_TYPE_POINT_CLOUD for tlv in result['tlvs'])
    assert not pc_found, "Point Cloud TLV should not be present for zero points"

    print("PASSED ✓")


def test_multiple_consecutive_frames():
    """Test parsing multiple frames concatenated in the stream."""
    print("Test: Multiple consecutive frames ...", end=" ")

    parser = FrameParser()

    # Build 5 frames and feed them all at once.
    all_data = b''
    for fn in range(1, 6):
        frame = build_mock_frame(frame_number=fn, points_data=[(fn, fn, fn, fn * 10, fn * 50)])
        all_data += frame

    parser.feed(all_data)

    # Parse all 5 frames.
    parsed = []
    while True:
        result = parser.parse_frame()
        if result is None:
            break
        parsed.append(result)

    assert len(parsed) == 5, f"Expected 5 frames, got {len(parsed)}"
    for i, result in enumerate(parsed):
        assert result['header']['frame_number'] == i + 1

    print("PASSED ✓")


def test_corrupted_frame_recovery():
    """Test that the parser recovers after a corrupted frame."""
    print("Test: Corrupted frame recovery ...", end=" ")

    parser = FrameParser()

    # Good frame 1.
    frame1 = build_mock_frame(frame_number=1, points_data=[(1, 1, 1, 10, 50)])
    # Corrupted bytes (looks like a partial magic word + garbage).
    corruption = MAGIC_WORD[:4] + b'\xFF' * 20
    # Good frame 2.
    frame2 = build_mock_frame(frame_number=2, points_data=[(2, 2, 2, 20, 100)])

    parser.feed(frame1 + corruption + frame2)

    result1 = parser.parse_frame()
    assert result1 is not None
    assert result1['header']['frame_number'] == 1

    # The parser should skip the corruption and find frame 2.
    result2 = parser.parse_frame()
    assert result2 is not None
    assert result2['header']['frame_number'] == 2

    print("PASSED ✓")


def test_csv_logger():
    """Test the CSV logger writes correct columns and data."""
    print("Test: CSV logger ...", end=" ")

    import tempfile
    import csv as csv_mod

    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as tmp:
        tmp_path = tmp.name

    try:
        logger = CSVLogger(tmp_path)
        logger.open()

        points = [
            {'x': 1.5, 'y': 2.5, 'z': 0.5, 'doppler': 0.1,
             'range_m': 3.0, 'snr': 10.0, 'elevation_rad': 0.05, 'azimuth_rad': 0.1},
            {'x': -0.5, 'y': 1.0, 'z': 0.3, 'doppler': -0.2,
             'range_m': 1.2, 'snr': 5.0, 'elevation_rad': -0.03, 'azimuth_rad': -0.07},
        ]
        logger.log_points("2025-01-01T12:00:00.000", 42, points)
        logger.close()

        # Read and verify the CSV.
        with open(tmp_path, 'r') as f:
            reader = csv_mod.DictReader(f)
            rows = list(reader)

        assert len(rows) == 2, f"Expected 2 rows, got {len(rows)}"
        assert set(rows[0].keys()) == set(CSV_COLUMNS), f"Column mismatch: {rows[0].keys()}"
        assert rows[0]['frame_number'] == '42'
        assert rows[0]['point_index'] == '0'
        assert rows[1]['point_index'] == '1'
        assert float(rows[0]['x']) == 1.5

    finally:
        os.unlink(tmp_path)

    print("PASSED ✓")


def test_extra_tlvs():
    """Test that non-point-cloud TLVs are correctly extracted but skipped."""
    print("Test: Extra TLVs ...", end=" ")

    # Build a frame with a point cloud and an extra occupancy features TLV (type 3002).
    fake_features_payload = struct.pack('<8f', *([1.0] * 8))
    extra_tlvs = [(3002, fake_features_payload)]

    frame = build_mock_frame(
        frame_number=55,
        points_data=[(1, 2, 3, 10, 50)],
        extra_tlvs=extra_tlvs
    )

    parser = FrameParser()
    parser.feed(frame)
    result = parser.parse_frame()
    assert result is not None
    assert result['header']['num_tlvs'] == 2  # point cloud + features

    types = [tlv['type'] for tlv in result['tlvs']]
    assert TLV_TYPE_POINT_CLOUD in types
    assert 3002 in types

    print("PASSED ✓")


# ─── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("TI IWRL6844 CPD Parser — Unit Tests")
    print("=" * 60)
    print()

    tests = [
        test_magic_word_detection,
        test_header_parsing,
        test_point_cloud_decoding,
        test_multiple_points,
        test_zero_points_frame,
        test_multiple_consecutive_frames,
        test_corrupted_frame_recovery,
        test_csv_logger,
        test_extra_tlvs,
    ]

    passed = 0
    failed = 0
    for test_func in tests:
        try:
            test_func()
            passed += 1
        except Exception as e:
            print(f"FAILED ✗ — {e}")
            failed += 1

    print()
    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed, {passed + failed} total")
    print("=" * 60)

    sys.exit(0 if failed == 0 else 1)
