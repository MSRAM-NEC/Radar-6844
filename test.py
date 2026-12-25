import time
import struct
import serial

CLI_PORT = '/dev/ttyACM0'
DATA_PORT = '/dev/ttyACM1'

cli_serial = serial.Serial(CLI_PORT, 115200, timeout=1)
data_serial = serial.Serial(DATA_PORT, 921600, timeout=1)

def send_config(config_file=r"/home/msram/Downloads/Radar-6844/Details of 6844/Configs/cpd.cfg", serial_port=cli_serial):
    with open(config_file, 'r') as f:
        lines = f.readlines()
    for line in lines:
        serial_port.write((line.rstrip('\r\n') + '\n').encode())
        time.sleep(0.01)
        serial_port.readline()
        serial_port.readline()

def wait_for_sync(serial_port):
    sync_pattern = b'\x02\x01\x04\x03\x06\x05\x08\x07'
    buffer = bytearray(b'\x00' * 8)
    while True:
        char = serial_port.read(1)
        if not char: continue
        buffer.pop(0)
        buffer += char
        if bytes(buffer) == sync_pattern:
            return True

def parse_header(serial_port):
    header_data = serial_port.read(32)
    packet_length = struct.unpack('<I', header_data[4:8])[0]
    num_tlvs = struct.unpack('<I', header_data[24:28])[0]
    return packet_length, num_tlvs

if __name__ == "__main__":
    send_config()
    wait_for_sync(data_serial)
    packet_length, num_tlvs = parse_header(data_serial)
    print(f"Packet Length: {packet_length}, Number of TLVs: {num_tlvs}")