import cv2
import cv2.aruco as aruco

# 使用 6x6_250 字典（常见，也是你的项目最可能用的）
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)

marker_id = 31
size = 600  # 输出分辨率，打印用300~800都可以

img = aruco.generateImageMarker(aruco_dict, marker_id, size)

cv2.imwrite("aruco_id31.png", img)
print("Saved as aruco_id31.png")
