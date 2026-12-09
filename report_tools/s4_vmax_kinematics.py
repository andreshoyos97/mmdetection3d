import glob
import os
import numpy as np
import pyarrow.parquet as pq

VMAX = "/scratch/gilbreth/hoyos/a2rl_vmax_data/a2rl-vmax"
OUT_NPZ = "/scratch/gilbreth/hoyos/paper1_analysis/s4_vmax_results.npz"
DELAYS_MS = [25.0, 50.0, 100.0]

def load_stream_by_scene(folder, val_col):
    """Load (utime_ns, values) arrays per scene for fast nearest-neighbor lookup."""
    by_scene = {}
    for path in sorted(glob.glob(os.path.join(VMAX, folder, "*.parquet"))):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096, columns=["scene", "utime", val_col]):
            for row in batch.to_pylist():
                by_scene.setdefault(row["scene"], []).append((row["utime"], row[val_col]))
    out = {}
    for sc, rows in by_scene.items():
        rows.sort(key=lambda x: x[0])
        ut = np.array([r[0] for r in rows], dtype=np.int64)
        vals = np.array([r[1] for r in rows], dtype=np.float64)
        out[sc] = (ut, vals)
    return out

def lookup_nearest(stream_map, scene, target_utimes, max_diff_ns=50_000_000):
    if scene not in stream_map:
        return None
    ut, vals = stream_map[scene]
    idx = np.searchsorted(ut, target_utimes)
    idx = np.clip(idx, 0, len(ut) - 1)
    prev_idx = np.clip(idx - 1, 0, len(ut) - 1)
    choose_prev = np.abs(ut[prev_idx] - target_utimes) < np.abs(ut[idx] - target_utimes)
    best = np.where(choose_prev, prev_idx, idx)
    valid = np.abs(ut[best] - target_utimes) <= max_diff_ns
    return vals[best], valid

print("Loading vn_gyro and kis_optical streams...")
gyro_map = load_stream_by_scene("vn_gyro", "rate")
opt_map = load_stream_by_scene("kis_optical", "vel_x")

print("Loading annotations and grouping by track instance...")
tracks = {}
for path in sorted(glob.glob(os.path.join(VMAX, "annotations", "*.parquet"))):
    pf = pq.ParquetFile(path)
    cols = ["scene", "instance", "token", "utime", "translation"]
    for batch in pf.iter_batches(batch_size=4096, columns=cols):
        for r in batch.to_pylist():
            key = (r["scene"], r["instance"])
            tracks.setdefault(key, []).append((r["utime"], r["token"], r["translation"]))

disp_by_delay = {d: [] for d in DELAYS_MS}
rot_frac_straight, rot_frac_corner = [], []
lat_rot_50ms, lat_tot_50ms = [], []

for (scene, inst), pts in tracks.items():
    if len(pts) < 3:
        continue
    pts.sort(key=lambda x: (x[0], x[1]))
    # Deduplicate identical timestamps if present
    dedup = [pts[0]]
    for p in pts[1:]:
        if p[0] > dedup[-1][0]:
            dedup.append(p)
    if len(dedup) < 3:
        continue

    t_ns = np.array([p[0] for p in dedup], dtype=np.int64)
    xyz = np.array([p[2] for p in dedup], dtype=np.float64)  # (T, 3)

    # 1. Interpolate positions at t - dt for Fig. 3 CDFs
    for d_ms in DELAYS_MS:
        dt_ns = int(d_ms * 1e6)
        t_past = t_ns - dt_ns
        valid = (t_past >= t_ns[0]) & (t_past <= t_ns[-1])
        # Reject gaps > 250 ms so we don't interpolate across occlusions
        idx_hi = np.searchsorted(t_ns, t_past)
        idx_hi = np.clip(idx_hi, 1, len(t_ns) - 1)
        gap_ok = (t_ns[idx_hi] - t_ns[idx_hi - 1]) <= 250_000_000
        mask = valid & gap_ok
        if not np.any(mask):
            continue

        x_past = np.interp(t_past[mask], t_ns, xyz[:, 0])
        y_past = np.interp(t_past[mask], t_ns, xyz[:, 1])
        dx = xyz[mask, 0] - x_past
        dy = xyz[mask, 1] - y_past
        disp = np.hypot(dx, dy)
        disp_by_delay[d_ms].append(disp)

        # 2. At dt = 50 ms, decompose into translation vs. ego yaw-rate rotation (Fig. 4)
        if d_ms == 50.0 and scene in gyro_map:
            gyro_vals, g_ok = lookup_nearest(gyro_map, scene, t_ns[mask])
            if gyro_vals is not None and np.any(g_ok):
                dt_s = 0.050
                wz = gyro_vals[g_ok, 2]  # yaw rate in rad/s
                rx = xyz[mask][g_ok, 0]
                ry = xyz[mask][g_ok, 1]
                obs_dx = dx[g_ok]
                obs_dy = dy[g_ok]

                # Rigid ego rotation induces apparent target shift: -(omega x r) * dt = [wz*ry, -wz*rx] * dt
                rot_dx = wz * ry * dt_s
                rot_dy = -wz * rx * dt_s
                rot_mag = np.hypot(rot_dx, rot_dy)
                tot_mag = np.maximum(np.hypot(obs_dx, obs_dy), 1e-6)
                frac = np.clip(rot_mag / tot_mag, 0.0, 2.0)

                corner_mask = np.abs(wz) > 0.15  # ~8.6 deg/s threshold
                rot_frac_corner.append(frac[corner_mask])
                rot_frac_straight.append(frac[~corner_mask])
                lat_rot_50ms.append(np.abs(rot_dy[corner_mask]))
                lat_tot_50ms.append(np.abs(obs_dy[corner_mask]))

print("\n=== Study S4 Summary (A2RL Vmax) ===")
save_dict = {}
for d_ms in DELAYS_MS:
    arr = np.concatenate(disp_by_delay[d_ms])
    save_dict[f"disp_{int(d_ms)}ms"] = arr
    p50, p90, p95, p99 = np.percentile(arr, [50, 90, 95, 99])
    print(f"dt = {d_ms:5.1f} ms | N={len(arr):6d} | p50={p50:.2f} m | p90={p90:.2f} m | p95={p95:.2f} m | p99={p99:.2f} m")

if rot_frac_corner:
    c_frac = np.concatenate(rot_frac_corner)
    s_frac = np.concatenate(rot_frac_straight)
    l_rot = np.concatenate(lat_rot_50ms)
    l_tot = np.maximum(np.concatenate(lat_tot_50ms), 1e-6)
    save_dict["rot_frac_corner"] = c_frac
    save_dict["rot_frac_straight"] = s_frac
    print(f"\nRotation share ||(w x r)dt|| / ||dp|| at 50 ms:")
    print(f"  Straights (|wz| <= 0.15 rad/s, N={len(s_frac)}): median = {np.median(s_frac)*100:.1f}%")
    print(f"  Corners   (|wz| >  0.15 rad/s, N={len(c_frac)}): median = {np.median(c_frac)*100:.1f}%")
    print(f"  Corner lateral shift from yaw alone: median = {np.median(l_rot):.2f} m (vs total lateral {np.median(l_tot):.2f} m)")

np.savez(OUT_NPZ, **save_dict)
print(f"\nSaved raw arrays for Fig. 3 & Fig. 4 plotting to {OUT_NPZ}")

