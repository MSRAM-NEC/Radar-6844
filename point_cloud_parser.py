"""
point_cloud_parser.py — TI IWRL6844 CPD Point Cloud TLV Decoder

This module decodes the Point Cloud TLV (Type = 3001) from the
IWRL6844 CPD firmware's binary telemetry stream.

Point Cloud TLV Structure:
  ┌───────────────────────────────────────────────────────────┐
  │  Point Units Header  (20 bytes = 5 × float32)             │
  │    elevationUnit   — radians per index unit               │
  │    azimuthUnit     — radians per index unit               │
  │    dopplerUnit     — m/s per index unit                   │
  │    rangeUnit       — meters per index unit                │
  │    snrUnit         — linear scale per index unit          │
  ├───────────────────────────────────────────────────────────┤
  │  Point[0]  (8 bytes)                                      │
  │    elevation   int8_t    (multiply by elevationUnit)      │
  │    azimuth     int8_t    (multiply by azimuthUnit)        │
  │    doppler     int16_t   (multiply by dopplerUnit)        │
  │    range       uint16_t  (multiply by rangeUnit)          │
  │    snr         uint16_t  (multiply by snrUnit)            │
  │  Point[1]  (8 bytes)                                      │
  │  ...                                                      │
  │  Point[N-1]  (8 bytes)                                    │
  └───────────────────────────────────────────────────────────┘

Coordinate Conversion:
  The firmware transmits points in compact spherical coordinates.
  We convert to Cartesian (x, y, z) using:
    x = range × cos(elevation) × sin(azimuth)
    y = range × cos(elevation) × cos(azimuth)
    z = range × sin(elevation)
"""

import struct
import math
import logging

logger = logging.getLogger(__name__)

# ─── Constants ──────────────────────────────────────────────────────────────────

# TLV type ID for the Point Cloud in CPD/SBR firmware.
TLV_TYPE_POINT_CLOUD = 3001

# Point Units header: 5 × float (little-endian) = 20 bytes.
POINT_UNITS_STRUCT = struct.Struct('<5f')
POINT_UNITS_SIZE = POINT_UNITS_STRUCT.size  # 20

# Single point struct: int8, int8, int16, uint16, uint16 = 8 bytes (little-endian).
POINT_STRUCT = struct.Struct('<bbhHH')
POINT_SIZE = POINT_STRUCT.size  # 8


# ─── Parser Function ───────────────────────────────────────────────────────────

def parse_point_cloud(tlv_payload: bytes, num_detected_obj: int = None) -> list:
    """
    Decode the Point Cloud TLV payload into a list of point dicts.

    Args:
        tlv_payload: Raw bytes of the TLV payload (after the 8-byte TLV header).
        num_detected_obj: Number of detected points from the frame header.
                          If None, it is inferred from the payload size.

    Returns:
        A list of dicts, each containing:
          - x (float):             Cartesian X in meters
          - y (float):             Cartesian Y in meters
          - z (float):             Cartesian Z in meters
          - doppler (float):       Doppler velocity in m/s
          - range_m (float):       Range in meters
          - snr (float):           Signal-to-Noise Ratio (linear)
          - elevation_rad (float): Elevation angle in radians
          - azimuth_rad (float):   Azimuth angle in radians

        Returns an empty list if the payload is too short or malformed.
    """
    payload_len = len(tlv_payload)

    # ── Validate minimum size ────────────────────────────────────────────────
    if payload_len < POINT_UNITS_SIZE:
        logger.warning(
            "Point Cloud TLV payload too short for units header "
            "(got %d bytes, need %d)", payload_len, POINT_UNITS_SIZE
        )
        return []

    # ── Parse the Point Units header ─────────────────────────────────────────
    units = POINT_UNITS_STRUCT.unpack_from(tlv_payload, 0)
    elevation_unit = units[0]   # radians per index
    azimuth_unit = units[1]     # radians per index
    doppler_unit = units[2]     # m/s per index
    range_unit = units[3]       # meters per index
    snr_unit = units[4]         # linear per index

    logger.debug(
        "Point units — elev: %.6f rad, azim: %.6f rad, dopp: %.6f m/s, "
        "rng: %.6f m, snr: %.6f",
        elevation_unit, azimuth_unit, doppler_unit, range_unit, snr_unit
    )

    # ── Determine point count ────────────────────────────────────────────────
    points_payload_len = payload_len - POINT_UNITS_SIZE
    inferred_count = points_payload_len // POINT_SIZE

    if num_detected_obj is not None:
        if num_detected_obj != inferred_count:
            logger.warning(
                "Point count mismatch: header says %d, payload implies %d "
                "(payload bytes after units = %d)",
                num_detected_obj, inferred_count, points_payload_len
            )
        # Use the smaller of the two to avoid reading past the buffer.
        num_points = min(num_detected_obj, inferred_count)
    else:
        num_points = inferred_count

    if num_points == 0:
        return []

    # ── Parse each point ─────────────────────────────────────────────────────
    points = []
    offset = POINT_UNITS_SIZE

    for i in range(num_points):
        if offset + POINT_SIZE > payload_len:
            logger.warning("Point %d/%d truncated — stopping", i, num_points)
            break

        try:
            elev_idx, azim_idx, dopp_idx, range_idx, snr_idx = \
                POINT_STRUCT.unpack_from(tlv_payload, offset)
        except struct.error as e:
            logger.warning("Failed to unpack point %d: %s", i, e)
            break

        # Scale indices to physical values.
        elevation_rad = elev_idx * elevation_unit
        azimuth_rad = azim_idx * azimuth_unit
        doppler = dopp_idx * doppler_unit
        range_m = range_idx * range_unit
        snr = snr_idx * snr_unit

        # Convert spherical to Cartesian coordinates.
        cos_elev = math.cos(elevation_rad)
        sin_elev = math.sin(elevation_rad)
        cos_azim = math.cos(azimuth_rad)
        sin_azim = math.sin(azimuth_rad)

        x = range_m * cos_elev * sin_azim
        y = range_m * cos_elev * cos_azim
        z = range_m * sin_elev

        points.append({
            'x': x,
            'y': y,
            'z': z,
            'doppler': doppler,
            'range_m': range_m,
            'snr': snr,
            'elevation_rad': elevation_rad,
            'azimuth_rad': azimuth_rad,
        })

        offset += POINT_SIZE

    logger.debug("Decoded %d points from Point Cloud TLV", len(points))
    return points
