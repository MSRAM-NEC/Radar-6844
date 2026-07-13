# TI AWRL6844 mmWave Radar Technical Specifications & Parsing Report

This document gathers all technical details regarding the **Texas Instruments (TI) AWRL6844 In-Cabin radar system** (for Seat Belt Reminder - SBR, Child Presence Detection - CPD, and Intrusion Detection - INDET), its C-firmware output transmission logic, and the Python parser implementation.

---

## 1. Overview of the In-Cabin Radar Demos
The AWRL6844 In-Cabin demos execute on a dual-subsystem TI mmWave radar:
* **MSS (Master Subsystem)**: Handles CLI configuration, power management, classification algorithms, and serial transmission (via UART/Data port).
* **DSS (DSP Subsystem)**: Performs heavy signal processing, including range/Doppler FFTs, CFAR detection, 3D Capon beamforming, and Point Cloud generation.

Data is output as a serialized stream of **Frames**. Each frame consists of a **Frame Header** followed by multiple **Type-Length-Value (TLV)** packets.

---

## 2. Frame Header Formats

Depending on the SDK and hardware variant, the system uses either a 40-byte or 48-byte header. The AWRL6844 L-SDK demo uses a **40-byte header** struct (`MmwDemo_output_message_headerID`), defined as follows:

| Field | C Data Type | Size (Bytes) | Description |
| :--- | :--- | :--- | :--- |
| **Magic Word** | `uint16_t[4]` | 8 | Frame sync pattern. Initialized in C as `0x0102`, `0x0304`, `0x0506`, `0x0708`. (Parsed in little-endian as `02 01 04 03 06 05 08 07`) |
| **Version** | `uint32_t` | 4 | Build SDK version ID |
| **Total Packet Len**| `uint32_t` | 4 | Total size of the frame (including header, TLVs, and padding) |
| **Platform** | `uint32_t` | 4 | Platform type code (e.g., `0xA6432`) |
| **Frame Number** | `uint32_t` | 4 | Monotonically increasing frame counter |
| **Time CPU Cycles** | `uint32_t` | 4 | CPU clock cycles when frame was created |
| **Num Detected Obj**| `uint16_t[2]` | 4 | Number of detected points (point cloud length) |
| **Num TLVs** | `uint32_t` | 4 | Number of TLV payload sections in this frame |
| **Subframe Num** | `uint32_t` | 4 | Subframe index (set to 0 for non-advanced frame config) |

> [!NOTE]
> The older AWR6843 SDK uses a **48-byte header** containing profiling metrics (tracking processing time, UART send margin, etc.) and a checksum instead of subframe fields.

---

## 3. TLV Types and Data Formats

Each TLV starts with an **8-byte header**:
* **Type** (`uint32_t` / 4 bytes): Identifies the payload data type.
* **Length** (`uint32_t` / 4 bytes): Length of the payload (excluding this 8-byte header).

The AWRL6844 In-Cabin demo utilizes the following TLV structures:

### A. Point Cloud (`MMWDEMO_OUTPUT_MSG_POINT_CLOUD` = 3001)
This TLV contains the 3D coordinates and metadata of all detected reflection points.
1. **Point Units (20 bytes)**: A header containing 5 floats (`float[5]`) defining the resolution scaling factors for the point data:
   * `elevationUnit` (rad)
   * `azimuthUnit` (rad)
   * `dopplerUnit` (m/s)
   * `rangeUnit` (m)
   * `snrUnit` (dB/linear scaling)
2. **Point Data Array (`numPoints * 8` bytes)**: Each point is encoded as an 8-byte compact struct:
   ```c
   typedef struct MmwDemo_output_message_UARTpoint_t {
       int8_t   elevation; // Spherical elevation index (multiply by elevationUnit)
       int8_t   azimuth;   // Spherical azimuth index (multiply by azimuthUnit)
       int16_t  doppler;   // Doppler velocity index (multiply by dopplerUnit)
       uint16_t range;     // Range index (multiply by rangeUnit)
       uint16_t snr;       // Reflection Signal-to-Noise Ratio (multiply by snrUnit)
   } MmwDemo_output_message_UARTpoint;
   ```

### B. Occupancy Features (`MMWDEMO_OUTPUT_MSG_OCCUPANCY_FEATURES` = 3002)
Contains the features extracted from the zones (typically used by classification algorithms).
* **Format**: A flat float array (`float[]`) of size:
  $$\text{numOccupancyBoxes} \times 32 \times 4 \text{ bytes}$$
* Each zone exports up to 32 features (such as point count, centroid coordinates, Z-spread, SNR-weighted density, and velocity spread).

### C. Occupancy Classification Results (`MMWDEMO_OUTPUT_MSG_OCCUPANCY_CLASSIFICATION_RES` = 1041)
Contains the occupancy/presence probabilities predicted by the classifier (e.g. SBR/CPD decision).
* **Format**: An array of `uint8_t` values of size:
  $$\text{numOccupancyBoxes} \times \text{numClasses}$$
* **SBR (2 Classes)**: Empty, Occupied.
* **CPD (3 Classes)**: Empty, Child, Adult.
* **Value Conversion**: In firmware, raw float probabilities are scaled to fixed-point by multiplying by `128.0` (Q7 format). The parser must divide the `uint8_t` value by `128.0` to reconstruct the float probability.

### D. Occupancy Height Results (`MMWDEMO_OUTPUT_MSG_OCCUPANCY_HEIGHT_RES` = 1042)
* **Format**: Float array (`float[]`) containing estimated occupant heights in meters.
* **Size**: `numOccupancyBoxes * 4` bytes.

### E. Intrusion Detection Results (`MMWDEMO_OUTPUT_MSG_INTRUSION_DET_INFO` = 12)
Used by the intrusion detection algorithm (INDET mode) to output box energy and state:
* **Format**:
  * `numberOfZones` (`uint32_t` / 4 bytes)
  * `occBoxSignal` (`float[numberOfZones]` / $4 \times \text{numberOfZones}$ bytes): Raw occupancy power levels.
  * `occBoxDecision` (`uint8_t[numberOfZones]` / $1 \times \text{numberOfZones}$ bytes): Binary decisions ($0 = \text{Free}$, $1 = \text{Intrusion}$).
* **Total Payload Size**: $4 + 5 \times \text{numberOfZones}$ bytes.

### F. Debug TLVs
* **Range Profile** (`MMWDEMO_OUTPUT_MSG_RANGE_PROFILE` = 2): Array of `uint32_t` power values for range bins.
* **Stats Info** (`MMWDEMO_OUTPUT_MSG_STATS` = 6): Timing, internal Temperatures (Rx, Tx, PM, DIG), and power rail readings.
* **Capon Heatmap** (`MMWDEMO_OUTPUT_DEBUG_CAPON_HEATMAP` = 2007)
* **Coarse Point Cloud** (`MMWDEMO_OUTPUT_DEBUG_CAPON_RAW_CFAR_POINT_CLOUD` = 2008)
* **Radar Cube Chunk** (`MMWDEMO_OUTPUT_DEBUG_RADAR_CUBE_FRESH_CHUNK` = 2006)
* **Averaged Macro-Doppler FFT** (`MMWDEMO_OUTPUT_DEBUG_AVERAGED_MACRO_DOPPLER_FFT` = 2008)

---

## 4. Firmware Serialization Implementation

The serialization logic is implemented in the MSS routine [MmwDemo_transmitProcessedOutputTask](file:///run/media/msram/Windows/ti/radar_toolbox_4_00_00_05/source/ti/examples/Automotive_InCabin_Security_and_Safety/AWRL6844_InCabin_Demos/src/mss/source/mmwave_demo_mss.c#L527-L1219).

Key behaviors:
1. **Alignment & Padding**: The total packet length must be aligned to a multiple of **32 bytes** (`MMWDEMO_OUTPUT_MSG_SEGMENT_LEN`). If the header and payloads sum to an unaligned value, null padding bytes are appended to the UART stream.
2. **UART Flush**: `UART_flushTxFifo(uartHandle)` is invoked at the end of every frame to ensure real-time transmission.

---

## 5. Python Parser Architecture

The Python implementation parses and processes the data using the following workflow:

```mermaid
graph TD
    A[Read COM Port Stream] --> B{Find Sync Pattern?}
    B -- No --> C[Shift Buffer / Read More]
    B -- Yes --> D[Extract 40-byte Frame Header]
    D --> E[Read Remaining packetLength Payload]
    E --> F[Iterate over numTLVs]
    F --> G{Parse TLV Type}
    G -- 3001 --> H[Parse Point Cloud Spherical Coordinates]
    G -- 12 --> I[Parse Intrusion Detection Zone States]
    G -- Other --> J[Skip / Save Debug]
    H --> K[Transform Spherical coordinates to Cartesian X, Y, Z]
    K --> L[Assign Points to Cabins / Occupancy Boxes]
    L --> M[Feed Confidence Smoothers & Classifiers]
```

### Spherical-to-Cartesian Transformation
Point clouds are received in spherical format $(\text{range}, \text{azimuth}, \text{elevation})$. The Python implementation transforms them to cartesian space $(x, y, z)$ and rotates/offsets based on the sensor position configuration:

$$x = \text{range} \times \cos(\text{elevation}) \times \sin(\text{azimuth})$$
$$y = \text{range} \times \cos(\text{elevation}) \times \cos(\text{azimuth})$$
$$z = \text{range} \times \sin(\text{elevation})$$

These are then rotated using pitch/yaw/roll angles (`yzRot`, `xyRot`, `xzRot`) and offset by (`xOffset`, `yOffset`, `zOffset`) to match the vehicle's coordinate space.
