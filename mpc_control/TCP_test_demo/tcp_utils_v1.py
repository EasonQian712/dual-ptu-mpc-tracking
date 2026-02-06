import re
import time
import socket

# 兼容两种 angles 回包：
# 1) 新协议：ANG;pan1;tilt1;pan2;tilt2
# 2) 旧协议：pan1;tilt1;pan2;tilt2
ANGLE_RE_OLD = re.compile(
    r'^-?\d+(?:\.\d+)?;-?\d+(?:\.\d+)?;-?\d+(?:\.\d+)?;-?\d+(?:\.\d+)?$'
)

class ArduinoLineBuffer:
    def __init__(self):
        self.buf = ""

    def poll_lines(self, sock, max_reads=3):
        lines = []
        for _ in range(max_reads):
            try:
                data = sock.recv(4096)
                if not data:
                    break
                self.buf += data.decode("utf-8", errors="ignore")
            except socket.timeout:
                break
            except OSError:
                break

        self.buf = self.buf.replace("\r", "\n")
        parts = self.buf.split("\n")
        self.buf = parts[-1]

        for ln in parts[:-1]:
            ln = ln.strip()
            if ln:
                lines.append(ln)
        return lines

    def drain(self, sock, max_rounds=10):
        for _ in range(max_rounds):
            got = self.poll_lines(sock, max_reads=10)
            if not got:
                break

def connect_to_arduino(ip: str, port: int, connect_timeout=3.0, io_timeout=0.02):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(connect_timeout)
    sock.connect((ip, port))
    sock.settimeout(io_timeout)
    return sock

def send_only(sock, cmd: str):
    sock.sendall((cmd + "\r").encode("utf-8"))

def _parse_angles_line(ln: str):
    # new: ANG;...
    if ln.startswith("ANG;"):
        parts = ln.split(";")
        if len(parts) == 5:
            pan1, tilt1, pan2, tilt2 = map(float, parts[1:])
            return pan1, tilt1, pan2, tilt2
        return None

    # old: a;b;c;d
    if ANGLE_RE_OLD.match(ln):
        pan1, tilt1, pan2, tilt2 = map(float, ln.split(";"))
        return pan1, tilt1, pan2, tilt2

    return None

def request_angles(sock, lb: ArduinoLineBuffer, timeout_s=1.0, use_new_cmd=True):
    # Arduino 端同时支持 "ANG?" 和 "send angles"
    send_only(sock, "ANG?" if use_new_cmd else "send angles")

    end = time.time() + timeout_s
    while time.time() < end:
        for ln in lb.poll_lines(sock, max_reads=5):
            parsed = _parse_angles_line(ln)
            if parsed is not None:
                return parsed
            # 其它行（HELLO/ERR/ACK）都忽略
        time.sleep(0.001)

    raise RuntimeError("Angles timeout / no valid angles line")

def send_pan_tilt_delta(sock, lb, ptu_id: int, d_pan_deg: float, d_tilt_deg: float):
    cmd = f"1;{int(ptu_id)};{int(round(d_pan_deg))};{int(round(d_tilt_deg))}"
    send_only(sock, cmd)
    lb.poll_lines(sock, max_reads=1)


def send_stepper_distance_cm(sock, lb: ArduinoLineBuffer, stepper_id: int, dist_cm: float):
    # 协议：2;stepper;dist;0
    cmd = f"2;{int(stepper_id)};{float(dist_cm):.2f};0"
    send_only(sock, cmd)
    lb.poll_lines(sock, max_reads=1)
