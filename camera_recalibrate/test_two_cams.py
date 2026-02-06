# import cv2 as cv

# cam0 = 0  # 和 calibration_settings.yaml 里的 camera0 一样
# cam1 = 1  # 和 calibration_settings.yaml 里的 camera1 一样

# cap0 = cv.VideoCapture(cam0)
# cap1 = cv.VideoCapture(cam1)

# cap0.set(3, 640)
# cap0.set(4, 480)
# cap1.set(3, 640)
# cap1.set(4, 480)

# if not cap0.isOpened():
#     print(f"Camera {cam0} could not be opened")
# if not cap1.isOpened():
#     print(f"Camera {cam1} could not be opened")

# while True:
#     ret0, frame0 = cap0.read()
#     ret1, frame1 = cap1.read()

#     if not ret0 or not ret1:
#         print("One of the cameras failed to return frame.")
#         break

#     cv.imshow("cam0", frame0)
#     cv.imshow("cam1", frame1)

#     if cv.waitKey(1) & 0xFF == 27:  # ESC 退出
#         break

# cap0.release()
# cap1.release()
# cv.destroyAllWindows()

# # 测试每个相机的idx
# import cv2

# for idx in range(5):  # 0~4 逐个试
#     cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)  # 强制用 DirectShow，很多 USB 摄像头更稳定
#     if not cap.isOpened():
#         print(f"Camera {idx} open FAILED")
#         continue

#     ret, frame = cap.read()
#     if not ret:
#         print(f"Camera {idx} read FAILED")
#         cap.release()
#         continue

#     print(f"Camera {idx} open OK, frame shape = {frame.shape}")
#     cv2.imshow(f"cam{idx}", frame)
#     cv2.waitKey(0)
#     cap.release()

# cv2.destroyAllWindows()

# # 测试能不能同时打开2个单目相机
# import cv2

# idx0 = 1  # 改成你想当 camera0 的 index
# idx1 = 2  # 改成你想当 camera1 的 index

# cap0 = cv2.VideoCapture(idx0, cv2.CAP_DSHOW)
# cap1 = cv2.VideoCapture(idx1, cv2.CAP_DSHOW)

# if not cap0.isOpened():
#     print(f"Camera {idx0} open FAILED")
# if not cap1.isOpened():
#     print(f"Camera {idx1} open FAILED")

# while True:
#     ret0, frame0 = cap0.read()
#     ret1, frame1 = cap1.read()

#     if not ret0 or not ret1:
#         print("One of the cameras failed to return frame.")
#         break

#     cv2.imshow("cam0", frame0)
#     cv2.imshow("cam1", frame1)
#     if cv2.waitKey(1) == 27:
#         break


import cv2

cap = cv2.VideoCapture(2, cv2.CAP_DSHOW)  # 用你当前的索引
ret, frame = cap.read()
print("frame shape:", frame.shape)  # (h, w, 3)
cap.release()

