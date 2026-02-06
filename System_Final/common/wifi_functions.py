import socket
import time

class wifi:
    def __init__(self):
        # Set server default and ask for the server IP.
        self.server_ip = '172.18.68.205'
        default_ip = input("Use default IP address? (Y/N)").strip().lower() # Only lowercase and strip the white spaces away.

        if default_ip != 'y':
            self.server_ip = input("Enter IP address:").strip()
        print("IP address is: " + self.server_ip)

        # Port is default for now. 
        self.server_port = 5000
        print(f"Server port is: {self.server_port}")

        self.client_socket = None  # Don't create socket yet
        self.max_retries = 12 # is one minute
        self.connected = False

    
    def connect(self):
        """Establish or re-establish the connection."""
        retries = 0
        while not self.connected and retries < self.max_retries:
            try:
                self.client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.client_socket.settimeout(10)  # Set timeout for connection
                self.client_socket.connect((self.server_ip, self.server_port))
                self.connected = True
                print("[INFO] Successfully connected to the TCP server.")
            except socket.timeout:
                print(f"\033[31m[ERROR] Connection timed out when connecting to {self.server_ip}:{self.server_port}. Retrying in 5 seconds...\033[0m")
            except Exception as e:
                print(f"\033[31m[ERROR] Connection failed: {e}. Retrying in 5 seconds...\033[0m")
            finally:
                if not self.connected:
                    retries += 1
                    time.sleep(5)  # Retry after a delay
    
    def send_command(self, command: str):
        """Send the commands."""
        try:
            if self.client_socket is None:
                self.connect()  # Connect on first use
            # Send command with carriage return as expected by Arduino
            full_command = command + '\r'
            self.client_socket.sendall(full_command.encode('utf-8'))
            #print(f"[INFO] Sent: {command}")
                
        except Exception as e:
            print(f"\033[31m[ERROR] : {e}\033[0m")

    def get_initial_angles(self):
        """Request the initial angles."""
        try:
            if self.client_socket is None:
                self.connect()
            self.client_socket.sendall(b"send angles\r")
            time.sleep(0.1)
            self.client_socket.settimeout(2.0)
            data = self.client_socket.recv(1024).decode('utf-8').strip()
            print("Received angles:", data)
                
            values = list(map(int, data.split(";")))
            if len(values) == 4:
                # PTU1: pan1, tilt1 | PTU2: pan2, tilt2
                return {
                    "pan1": values[0],
                    "tilt1": values[1],
                    "pan2": values[2],
                    "tilt2": values[3]
                }
            else:
                raise ValueError("Unexpected number of values received.")
        except Exception as e:
            print("Error reading initial angles:", e)
            return {
                "pan1": 0, "tilt1": 0,
                "pan2": 0, "tilt2": 0
            }
        
    def close(self):
        """Cleanly close the TCP connection."""
        if self.client_socket:
            try:
                # This tells the server you are done sending and receiving
                self.client_socket.shutdown(socket.SHUT_RDWR)
            except Exception as e:
                # You can get an error if the socket was already closed by the server
                print(f"[WARN] Socket shutdown error (probably already closed): {e}")
            finally:
                self.client_socket.close()
                self.client_socket = None
                self.connected = False
                print("[INFO] TCP connection closed.")


    
    @staticmethod
    def create_translation_command(id, distance):
        """Create a command for the stepper motors"""
        STEP_id = 2 # Hardcoded id type of the steppers.
        command = f"{STEP_id};{id};{distance};{0};" # Last element is not used for the translation. It is kept for modularity and simplicity. 
        #print(f"[INFO] To send STEP {id}: {STEP_id};{id};{distance};{0};")
        return command
    
    @staticmethod
    def create_pan_tilt_command(id, pan, tilt):
        """Create a command for the pan and tilt angles."""
        PTU_id = 1 # Set the actuator type id as 1.
        # Only send when angle set is different:
        pan = pan
        tilt = tilt
        command = f"{(PTU_id)};{(id)};{(pan)};{(tilt)};"
        #print(f"[INFO] To send PTU {id}:{PTU_id};{id};{-pan};{-tilt};")
        return command