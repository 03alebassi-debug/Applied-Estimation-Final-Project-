import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist  
from scipy.optimize import linear_sum_assignment 
from Simulation.World import World
from Simulation.Robot import Robot
from Simulation.Sensor import Sensor
from EKF_SLAM.EKF_SLAM import EKF_SLAM
import Simulation.Visualization as Visualization

DT = 0.5
WHEEL_BASE = 0.5
WHEEL_RADIUS = 0.1
TICKS_PER_REV = 360

def calculate_ospa(gt, est, c=5.0, p=2.0):
    m = len(gt)
    n = len(est)
    
    if m == 0 and n == 0: return 0.0
    if m == 0 or n == 0: return c 
    
    dists = cdist(gt, est)
    
    dists_c = np.minimum(dists, c)
    
    row_ind, col_ind = linear_sum_assignment(dists_c)
    
    match_cost = np.sum(dists_c[row_ind, col_ind] ** p)
    
    cardinality_diff = abs(n - m)
    cardinality_cost = cardinality_diff * (c ** p)
    
    total_cost = match_cost + cardinality_cost
    ospa_score = (total_cost / max(n, m)) ** (1/p)
    
    return ospa_score

def evaluate_landmarks_nn(gt_landmarks, est_landmarks):
    if len(est_landmarks) == 0:
        return np.inf, 0, 0, len(gt_landmarks), 0

    dists = cdist(gt_landmarks, est_landmarks)
    MATCH_THRESHOLD = 2.0
    
    matched_gt_indices = set()
    matched_est_indices = set()
    errors = []
    
    flat_indices = np.argsort(dists, axis=None)
    
    for idx in flat_indices:
        r, c = np.unravel_index(idx, dists.shape)
        distance = dists[r, c]
        
        if distance > MATCH_THRESHOLD:
            break 
            
        if r not in matched_gt_indices and c not in matched_est_indices:
            matched_gt_indices.add(r)
            matched_est_indices.add(c)
            errors.append(distance)
            
    errors = np.array(errors)
    mean_error = np.mean(errors) if len(errors) > 0 else 0.0
    std_error = np.std(errors) if len(errors) > 0 else 0.0
    
    n_matches = len(matched_gt_indices)
    n_missed = len(gt_landmarks) - n_matches
    n_false_positives = len(est_landmarks) - len(matched_est_indices)
    
    return mean_error, std_error, n_matches, n_missed, n_false_positives

def plot_analysis(robot_errors, uncertainty, ospa_history):
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(robot_errors, 'b-', label='Position Error')
    plt.title(f"Robot Position Error (Avg: {np.mean(robot_errors):.2f}m)")
    plt.xlabel("Step")
    plt.ylabel("Error (m)")
    plt.grid(True)
    
    plt.subplot(1, 3, 2)
    plt.plot(uncertainty, color='orange', label='Trace(Sigma)')
    plt.title("Robot Pose Uncertainty")
    plt.xlabel("Step")
    plt.ylabel("Trace")
    plt.grid(True)

    plt.subplot(1, 3, 3)
    plt.plot(ospa_history, 'm-', label='OSPA (c=5, p=2)')
    
    final_ospa = ospa_history[-1] if len(ospa_history) > 0 else 0.0
        
    plt.title(f"OSPA Metric (Final: {final_ospa:.3f})")
    plt.xlabel("Step")
    plt.ylabel("OSPA Distance")
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()

def check_sigma_health(Sigma, step):
    is_symmetric = np.allclose(Sigma, Sigma.T, atol=1e-12)
    eigenvalues = np.linalg.eigvals(Sigma)
    is_positive_definite = np.all(eigenvalues > 0)
    
    if not is_symmetric:
        max_diff = np.max(np.abs(Sigma - Sigma.T))
        print(f"[Step {step}] Warning: Sigma is not symmetric. Max diff: {max_diff}")
    if not is_positive_definite:
        min_eig = np.min(eigenvalues)
        print(f"[Step {step}] Error: Sigma is not positive-definite. Min Eigenvalue: {min_eig}")
        
    return is_symmetric, is_positive_definite

def get_controls(t, pattern='complex'):
    if pattern == 'constant':
        return 1.0, 0.1
    elif pattern == 'figure-8':
        v = 1.0
        omega = 0.5 * np.sin(0.5 * t) 
        return v, omega
    elif pattern == 'complex':
        v = 1.0 + 0.5 * np.cos(0.2 * t)
        omega = 0.2 * np.sin(0.5 * t) + 0.5 * np.cos(0.3 * t)
        return v, omega

def main():
    world = World(n_landmarks=15, size=30.0, seed=42, layout='random')
    landmarks = world.get_landmarks()
    
    robot = Robot(
        alpha1=0.1, alpha2=0.1, alpha3=0.1, alpha4=0.1,
        wheel_base=WHEEL_BASE, wheel_radius=WHEEL_RADIUS,
        ticks_per_rev=TICKS_PER_REV, dt=DT,
        initial_pose=(0.0, 0.0, 0.0)
    )
    
    sensor = Sensor(
        range=15.0, sigma_d=0.3, sigma_theta=0.01,
        p_dropout=0.1, p_spurious=0.015, p_glitch=0.2, bias=0.06
    )

    R_motion = np.diag([0.1, 0.1, 0.05])
    Q_meas = np.diag([1.5**2, 0.1**2])
    
    ekf = EKF_SLAM(
        dt=DT, E=TICKS_PER_REV, R=WHEEL_RADIUS, B=WHEEL_BASE,
        R_motion_noise=R_motion, Q_measurement_noise=Q_meas,
        alpha=5.0, 
        add_landmark_threshold=2.0
    )
    ekf.mu[:3] = [0, 0, 0.0] 

    T_steps = int(100/DT)
    
    errors = []
    robot_uncertainty = []
    ospa_history = []  
    ekf_history = []

    plt.ion() 

    #v, omega = 1.0, 0.05
    
    for t in range(T_steps):
        current_time = t * DT
        associations = None 

        if t<60:

            v, omega = get_controls(current_time, pattern='figure-8')

        elif t>=60 and t<150:
            v, omega = 1.0, 0.1
        else:
            v, omega = get_controls(current_time, pattern='figure-8') 

        e_l, e_r = robot.step(v, omega)
        true_state = robot.ground_truth[-1]
        raw_z = sensor.measure(true_state, landmarks)
        
        valid_z = [z for z in raw_z if z[0] is not None]

        v_odom, w_odom, dx, dy, dtheta = ekf.odometry(e_l, e_r, ekf.mu[:3])
        ekf.prediction(v_odom, np.array([dx, dy, dtheta]))

        if len(valid_z) > 0:
            associations = ekf.data_association(valid_z)
            ekf.update(associations)
        
        sym_ok, pos_ok = check_sigma_health(ekf.Sigma, t)
        if not sym_ok or not pos_ok:
            plt.pause(5) 
            pass

        ekf_history.append(ekf.mu[:3].copy())
        errors.append(np.linalg.norm(np.array(true_state[:2]) - ekf.mu[:2]))
        robot_uncertainty.append(np.trace(ekf.Sigma[:3, :3]))

        current_est_landmarks = []
        for l_id, idx in ekf.map_landmarks.items():
            current_est_landmarks.append([ekf.mu[idx], ekf.mu[idx+1]])
        est_landmarks_arr = np.array(current_est_landmarks) if current_est_landmarks else np.empty((0, 2))
        
        ospa_val = calculate_ospa(landmarks, est_landmarks_arr, c=5.0, p=2.0)
        ospa_history.append(ospa_val)

        Visualization.plot_state(
            np.array(robot.ground_truth), 
            np.array(ekf_history), 
            landmarks, 
            ekf.mu, 
            ekf.Sigma, 
            ekf.map_landmarks,
            associations=associations, 
            measurements=valid_z, 
            pause_time=0.01
        )     

    plt.ioff()
    plt.close()

    gt_path = np.array(robot.ground_truth)
    est_path = np.array(ekf_history)
    
    final_est_landmarks = []
    for l_id, idx in ekf.map_landmarks.items():
        final_est_landmarks.append([ekf.mu[idx], ekf.mu[idx+1]])
    est_landmarks_arr = np.array(final_est_landmarks) if final_est_landmarks else np.empty((0, 2))

    rmse_traj = np.sqrt(np.mean(np.array(errors)**2))
    
    lm_mean, lm_std, lm_matches, lm_missed, lm_fp = evaluate_landmarks_nn(landmarks, est_landmarks_arr)
    final_ospa = calculate_ospa(landmarks, est_landmarks_arr)

    print("\n=== Comprehensive Evaluation (EKF) ===")
    print(f"Trajectory RMSE: {rmse_traj:.3f} m")
    print(f"Final OSPA Score: {final_ospa:.3f} (Lower is better)")
    print(f"Landmarks Found: {lm_matches}/{len(landmarks)}")
    print(f"False Positives: {lm_fp}")
    print(f"Avg Dist (of matches only): {lm_mean:.3f} m")
    
    plt.figure(figsize=(12, 10))
    plt.title(f"EKF SLAM Final Result (OSPA: {final_ospa:.3f})", fontsize=14, fontweight='bold')
    plt.scatter(landmarks[:,0], landmarks[:,1], c='black', marker='x', s=100, linewidth=2, label='True Landmarks', zorder=1)
    if len(est_landmarks_arr) > 0:
        plt.scatter(est_landmarks_arr[:,0], est_landmarks_arr[:,1], c='blue', marker='o', s=80, edgecolors='black', label='Est Landmarks', zorder=2)
    plt.plot(gt_path[:,0], gt_path[:,1], 'g-', linewidth=2, label='Ground Truth', zorder=3)
    plt.plot(est_path[:,0], est_path[:,1], 'r--', linewidth=2, label='Estimated Path', zorder=4)
    plt.legend(loc='upper right')
    plt.axis('equal')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")

    plot_analysis(errors, robot_uncertainty, ospa_history)
    
    print("\nDisplaying final results...")
    plt.show()

if __name__ == "__main__":
    main()