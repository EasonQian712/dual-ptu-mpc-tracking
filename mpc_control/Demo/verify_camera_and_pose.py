import time
import numpy as np
import cv2

from utils_demo import (
    open_camera, read_frame,
    make_aruco_detector, detect_markers, find_marker_pose,
    rodrigues_to_R,
)

# =========================
# EDIT THESE
# =========================
CAM_INDEX = 1                       # left=2 / right=1 (example)
INTRINSICS_NPZ = "right_intrinsics.npz"
ARUCO_DICT_NAME = "DICT_ARUCO_ORIGINAL"

MARKER_ID = 31
MARKER_SIZE_M = 0.072               # IMPORTANT: physical size (meters)

W, H = 640, 480                     # MUST match runtime frames
N_STATIC = 120                      # samples for stability
SHOW = True

# scale test: you will move marker by known distance
DO_SCALE_TEST = True
MOVE_DIST_M = 0.05                  # e.g. 5 cm
N_POS = 80                          # samples per position

# =========================
def rvec_tvec_from_marker(frame, detector, K, dist):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids = detect_markers(gray, detector)
    rvec, tvec, _ = find_marker_pose(corners, ids, MARKER_ID, K, dist, MARKER_SIZE_M)
    if rvec is None or tvec is None:
        return None, None, None, None

    # marker center pixel as mean of 4 corners (rough but useful)
    ids_flat = ids.reshape(-1) if ids is not None else None
    uv = None
    if ids_flat is not None:
        for i, mid in enumerate(ids_flat):
            if int(mid) == int(MARKER_ID):
                c = corners[i].reshape(-1, 2)
                uv = c.mean(axis=0)
                break

    return rvec.reshape(3, 1), tvec.reshape(3, 1), corners, uv

def stats_xyz(arr3):
    arr3 = np.asarray(arr3, float)
    mu = arr3.mean(axis=0)
    sd = arr3.std(axis=0)
    return mu, sd, float(np.linalg.norm(sd))

def rot_angle_deg(R1, R2):
    R = R2 @ R1.T
    tr = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    ang = np.degrees(np.arccos(tr))
    return float(ang)

def gather_samples(cap, detector, K, dist, N, label=""):
    t_list = []
    R_list = []
    uv_list = []
    rms_list = []

    got = 0
    tries = 0
    while got < N and tries < N * 30:
        tries += 1
        frame = read_frame(cap)
        if frame is None:
            continue
        rvec, tvec, corners, uv = rvec_tvec_from_marker(frame, detector, K, dist)
        if rvec is None:
            if SHOW:
                cv2.putText(frame, f"{label} NO MARKER", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
                cv2.imshow("quick_check_intrinsics", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    return None
            continue

        R = rodrigues_to_R(rvec)
        t = tvec.reshape(3)

        # reprojection rms (marker corners)
        # We compute with cv2.projectPoints for this marker pose:
        c = None
        if corners is not None:
            # pick the correct marker corners in same order used by find_marker_pose
            # corners returned by detect_markers are per marker; assume first match is correct already.
            # For safety, recompute using the uv from corners we already used above:
            pass

        # We'll use a simple proxy: use find_marker_pose's internal fit quality if you output it.
        # If not available, skip rms (set NaN).
        rms = np.nan

        t_list.append(t)
        R_list.append(R)
        if uv is not None:
            uv_list.append(uv.reshape(2))
        rms_list.append(rms)
        got += 1

        if SHOW:
            cv2.putText(frame, f"{label} OK {got}/{N}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            if uv is not None:
                cv2.circle(frame, (int(uv[0]), int(uv[1])), 4, (0,255,0), -1)
            cv2.imshow("quick_check_intrinsics", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                return None

    if got < max(10, N // 3):
        return None

    return {
        "t": np.array(t_list, float),
        "R": np.array(R_list, float),
        "uv": np.array(uv_list, float) if len(uv_list) > 0 else None,
        "rms": np.array(rms_list, float),
    }

def print_K_sanity(K, W, H):
    fx, fy = float(K[0,0]), float(K[1,1])
    cx, cy = float(K[0,2]), float(K[1,2])
    print("=== K sanity ===")
    print(f"frame size: {W} x {H}")
    print(f"fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")
    # sanity ranges (rough but very diagnostic)
    ok_center = (0.35*W < cx < 0.65*W) and (0.35*H < cy < 0.65*H)
    print(f"[CHECK] principal point near image center? -> {ok_center}")
    if not ok_center:
        print("        !!! cx/cy looks inconsistent with runtime resolution.")
        print("        -> likely you are using different resolution than calibration.")
    print("================\n")

def main():
    intr = np.load(INTRINSICS_NPZ)
    K = intr["K"].astype(np.float64)
    dist = intr["dist"].astype(np.float64).reshape(-1)

    print("K =\n", K)
    print("dist =", dist)
    
    print_K_sanity(K, W, H)

    cap = open_camera(CAM_INDEX, W, H)
    detector = make_aruco_detector(ARUCO_DICT_NAME)

    print("===== QUICK INTRINSICS CHECK =====")
    print("1) Keep camera + marker BOTH STATIC for ~5 seconds.")
    print("   Press ESC to quit.\n")

    # ---------- static stability ----------
    s0 = gather_samples(cap, detector, K, dist, N_STATIC, label="STATIC")
    if s0 is None:
        print("[FAIL] Cannot get enough marker samples. Check visibility/ID/size.")
        cap.release()
        cv2.destroyAllWindows()
        return

    t0_mu, t0_sd, t0_sd_norm = stats_xyz(s0["t"])
    print("=== STATIC stability (PnP) ===")
    print("t_mean (m) =", np.array_str(t0_mu, precision=4))
    print("t_std  (m) =", np.array_str(t0_sd, precision=6), f" | ||std||={t0_sd_norm:.6f} m")
    
    # 诊断距离和Z轴
    distance = np.linalg.norm(t0_mu)
    print(f"\n[DIAGNOSTIC]")
    print(f"  Estimated distance: {distance*100:.1f} cm")
    print(f"  Z-axis value: {t0_mu[2]*100:+.1f} cm")
    if t0_mu[2] < 0:
        print(f"  ⚠️⚠️⚠️ Z is NEGATIVE! Marker should be in front (+Z), not behind!")
        print(f"  → Most likely cause: MARKER_SIZE_M is wrong!")
        print(f"  → Current setting: {MARKER_SIZE_M*100:.1f} cm")
        print(f"  → ACTION: Measure your marker precisely with calipers.")
    elif t0_mu[2] < 0.15:
        print(f"  ⚠️ Z is very small (<15cm), seems wrong if marker is further.")
        print(f"  → Check MARKER_SIZE_M setting: {MARKER_SIZE_M*100:.1f} cm")
    else:
        print(f"  ✓ Z-axis direction looks reasonable.")

    # rotation jitter
    R0 = s0["R"]
    angs = []
    Rref = R0[0]
    for i in range(1, R0.shape[0]):
        angs.append(rot_angle_deg(Rref, R0[i]))
    angs = np.array(angs, float)
    print(f"rot_jitter: mean={angs.mean():.4f} deg, std={angs.std():.4f} deg, max={angs.max():.4f} deg")

    # uv jitter
    if s0["uv"] is not None and len(s0["uv"]) > 10:
        uv = s0["uv"]
        uv_mu = uv.mean(axis=0)
        uv_sd = uv.std(axis=0)
        print(f"uv_mean(px)=({uv_mu[0]:.1f},{uv_mu[1]:.1f})  uv_std(px)=({uv_sd[0]:.3f},{uv_sd[1]:.3f})")
    print("==============================\n")

    # quick interpretation
    print("=== RULE OF THUMB (static) ===")
    print("- If ||t_std|| < 0.002 m (2mm) and rot max < 0.5 deg -> usually OK.")
    print("- If t_std is large (>= 1cm) or rot jitter > 1-2 deg -> intrinsics/dist/marker size likely wrong, or corners noisy.")
    print("==============================\n")

    # ---------- scale test ----------
    if DO_SCALE_TEST:
        print("2) SCALE TEST:")
        print(f"   Put marker at POS A, keep still, press 's' to sample {N_POS} frames.")
        print(f"   Then move marker by exactly {MOVE_DIST_M*100:.1f} cm to POS B (use a ruler), keep still, press 's' again.")
        print("   (Press ESC to quit)\n")

        pos_means = []
        pos_rots = []

        for k in range(2):
            while True:
                frame = read_frame(cap)
                if frame is None:
                    continue
                cv2.putText(frame, f"SCALE: position {'A' if k==0 else 'B'}  press 's' to sample",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                cv2.imshow("quick_check_intrinsics", frame)
                key = cv2.waitKey(10) & 0xFF
                if key == 27:
                    cap.release(); cv2.destroyAllWindows(); return
                if key == ord('s'):
                    break

            sk = gather_samples(cap, detector, K, dist, N_POS, label=f"POS{'A' if k==0 else 'B'}")
            if sk is None:
                print("[FAIL] Not enough samples at this position. Keep marker visible and steady.")
                cap.release(); cv2.destroyAllWindows(); return

            t_mu, t_sd, _ = stats_xyz(sk["t"])
            pos_means.append(t_mu)
            pos_rots.append(sk["R"][0])
            print(f"[POS {'A' if k==0 else 'B'}] t_mean=", np.array_str(t_mu, precision=5),
                  "  t_std=", np.array_str(t_sd, precision=6))

        A = pos_means[0]
        B = pos_means[1]
        d = B - A
        dnorm = float(np.linalg.norm(d))
        scale_ratio = dnorm / MOVE_DIST_M if MOVE_DIST_M > 1e-9 else np.nan

        print("\n=== SCALE RESULT ===")
        print("Δt (m) =", np.array_str(d, precision=5))
        print(f"||Δt|| = {dnorm:.5f} m   (expected {MOVE_DIST_M:.5f} m)")
        print(f"scale_ratio = {scale_ratio:.3f}   (1.00 is perfect)")
        print("Interpretation:")
        print("- scale_ratio ~ 0.8 : your system underestimates depth/scale (common: marker size wrong, resolution mismatch, bad K).")
        print("- scale_ratio differs between left/right: very often resolution mismatch or one camera intrinsics poor.\n")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
