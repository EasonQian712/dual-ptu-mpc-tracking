

class KalmanFilter1D:
    def __init__(self, process_variance, measurement_variance, initial_estimate=0.0, initial_error=1.0):
        self.x = initial_estimate  # Initial state estimate
        self.P = initial_error     # Initial estimate covariance
        self.Q = process_variance  # Process noise covariance
        self.R = measurement_variance  # Measurement noise covariance

    def update(self, measurement):
        # Prediction step
        self.P = self.P + self.Q

        # Kalman gain
        K = self.P / (self.P + self.R)

        # Correction step
        self.x = self.x + K * (measurement - self.x)
        self.P = (1 - K) * self.P

        return self.x
