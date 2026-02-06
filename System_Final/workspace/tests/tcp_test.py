# import socket

# # ==== 修改成你在串口看到的 Arduino IP 地址 ====
# ARDUINO_IP = "192.168.137.148"
# PORT = 5000

# def connect_to_arduino(ip, port):
#     print(f"Connecting to Arduino at {ip}:{port} ...")

#     s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
#     s.connect((ip, port))

#     print("Connected successfully!\n")
#     return s

# def send_command(sock, cmd):
#     # Arduino 代码用 readStringUntil('\r')，所以必须以 '\r' 结尾
#     message = cmd + "\r"
#     sock.sendall(message.encode())

#     # Arduino 回应通常是单行，因此这里一次 recv 就够
#     data = sock.recv(1024).decode().strip()
#     return data

# if __name__ == "__main__":
#     sock = connect_to_arduino(ARDUINO_IP, PORT)

#     print("Now you can type commands.")
#     print("Examples:")
#     print("   send angles")
#     print("   1;1;10;0    (PTU1 pan +10°)")
#     print("   1;1;0;-5    (PTU1 tilt -5°)")
#     print("   2;1;5;0     (Stepper1 forward 5cm)")
#     print("Type 'exit' to quit.\n")

#     while True:
#         cmd = input("Enter command: ")

#         if cmd.lower() == "exit":
#             break

#         reply = send_command(sock, cmd)
#         print("Arduino replied:", reply)

#     sock.close()
#     print("Connection closed.")

import socket
import time

# ==== 修改成你在串口看到的 Arduino IP 地址 ====
ARDUINO_IP = "192.168.137.101"
PORT = 5000

# 收包策略：命令发出后，最多等这么久收集回包（秒）
RECV_WINDOW_DEFAULT = 0.25
RECV_WINDOW_QUERY = 0.60

# 单次 recv 超时（秒）——要短，不然“无回包命令”会卡住
SOCKET_TIMEOUT = 0.12


def connect_to_arduino(ip, port):
    print(f"Connecting to Arduino at {ip}:{port} ...")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(2.0)
    s.connect((ip, port))

    # 后续读写用短超时，避免无回包命令卡死
    s.settimeout(SOCKET_TIMEOUT)

    print("Connected successfully!")

    # 读掉启动时可能发的 HELLO 行
    hello = recv_all_available(s, window_s=0.30)
    if hello.strip():
        print("[BOOT RX]")
        print(hello.strip())

    print()
    return s


def send_line(sock, cmd: str):
    # Arduino 以 '\r' 作为行结束
    msg = (cmd + "\r").encode("ascii", errors="ignore")
    sock.sendall(msg)


def recv_all_available(sock, window_s=RECV_WINDOW_DEFAULT):
    """
    在 window_s 时间内尽可能多地收集返回数据。
    不保证有数据；没有就返回空字符串。
    """
    deadline = time.time() + float(window_s)
    chunks = []

    while time.time() < deadline:
        try:
            data = sock.recv(4096)
            if not data:
                # 远端关闭连接
                raise ConnectionError("Connection closed by Arduino.")
            chunks.append(data)
            # 如果读到数据，再给一点点时间继续收（防止分包）
            deadline = max(deadline, time.time() + 0.05)
        except socket.timeout:
            # 当前没有更多数据了
            break

    if not chunks:
        return ""
    raw = b"".join(chunks).decode("utf-8", errors="replace")
    # 统一换行显示
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    return raw


def normalize_cmd(cmd: str) -> str:
    c = cmd.strip()
    # 兼容你手打小写
    if c.lower() == "id?":
        return "ID?"
    if c.lower() == "stp?":
        return "STP?"
    if c.lower() == "ang?":
        return "ANG?"
    if c.lower() == "angc?":
        return "ANGC?"
    return c


def is_query_cmd(cmd: str) -> bool:
    c = cmd.strip()
    return (c.endswith("?") or c.lower() == "send angles")


def main():
    sock = connect_to_arduino(ARDUINO_IP, PORT)

    print("Now you can type commands.")
    print("Examples:")
    print("   send angles   / ANG?   / ANGC?")
    print("   ID?           / STP?")
    print("   1;2;10;0      (PTU2 pan +10°)")
    print("   2;2;1;0       (Stepper2 +1cm)")
    print("   STOP          (if supported)")
    print("Type 'exit' to quit.\n")

    while True:
        cmd_in = input("Enter command: ").strip()
        if not cmd_in:
            continue
        if cmd_in.lower() == "exit":
            break

        cmd = normalize_cmd(cmd_in)

        try:
            send_line(sock, cmd)

            # 查询命令：多等一会儿收回包
            window = RECV_WINDOW_QUERY if is_query_cmd(cmd) else RECV_WINDOW_DEFAULT
            reply = recv_all_available(sock, window_s=window)

            if reply.strip():
                print("Arduino replied:\n" + reply.strip())
            else:
                print("Arduino replied: (no reply)")

                # 对运动命令给个提示：用 STP? 看步进是否在动
                if cmd.startswith("2;"):
                    print("Tip: try 'STP?' to check stepper pos/target (if firmware supports it).")

        except (ConnectionError, ConnectionAbortedError, ConnectionResetError, BrokenPipeError, OSError) as e:
            print(f"[ERROR] Connection lost: {e}")
            print("Try restarting the Arduino server and re-run this script.")
            break

    try:
        sock.close()
    except Exception:
        pass
    print("Connection closed.")


if __name__ == "__main__":
    main()
