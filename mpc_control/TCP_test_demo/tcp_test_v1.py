from tcp_utils_v1 import ArduinoLineBuffer, connect_to_arduino, request_angles, send_pan_tilt_delta

ARDUINO_IP = "192.168.137.61"
ARDUINO_PORT = 5000

def main():
    sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
    lb = ArduinoLineBuffer()

    # 不 drain，先看看 Arduino greet/err/ack
    for ln in lb.poll_lines(sock, max_reads=20):
        print("BOOT RX:", ln)

    for k in range(20):
        pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=1.0)
        print(f"[{k}] ANGLES: p1={pan1:.1f} t1={tilt1:.1f}  p2={pan2:.1f} t2={tilt2:.1f}")

        send_pan_tilt_delta(sock, lb, ptu_id=2, d_pan_deg=+1, d_tilt_deg=0)

        # 读出 ACK/ERR（如果 SEND_ACK=1）
        extra = lb.poll_lines(sock, max_reads=20)
        for ln in extra:
            print("  RX:", ln)

    sock.close()

if __name__ == "__main__":
    main()
