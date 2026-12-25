import serial, time, sys

def send_config(port, cfg_file):
    # Open CLI UART at 115200 baud. Timeout=1s prevents blocking forever.
    with serial.Serial(port, 115200, timeout=1) as ser:
        for line in open(cfg_file):
            cmd = line.strip()
            # Skip empty lines and comment lines
            if not cmd or cmd.startswith('%'):
                continue
            print(f"Sending: {cmd}")
            ser.write((cmd + '\n').encode())
            time.sleep(0.1)  # Allow radar time to execute and reply
            
            # Read all available bytes from response buffer
            resp = ser.read(ser.in_waiting or 1024).decode(errors='ignore')
            print(f"Response: {resp.strip()}\n" + "-"*30)
            if "Error" in resp:
                print("Error occurred. Exiting.")
                sys.exit(1)

if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyACM0"
    send_config(port, "config.cfg")
