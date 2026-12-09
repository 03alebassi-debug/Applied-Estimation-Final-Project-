import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist  
from scipy.optimize import linear_sum_assignment 
from Simulation.World import World
from Simulation.Robot import Robot
from Simulation.Sensor import Sensor
from FastSLAM.FastSLAM_1 import FastSLAM
from FastSLAM.Visualization import plot_state 

DT = 0.5
WHEEL_BASE = 0.5
WHEEL_RADIUS = 0.1
TICKS_PER_REV = 360
INITIAL_POSE = (0.0, 0.0, 0.0)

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
    plt.plot(uncertainty, color='orange', label='Particle Variance')
    plt.title("Robot Pose Uncertainty")
    plt.xlabel("Step")
    plt.ylabel("Trace(Cov)")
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
    world = World(n_landmarks=15, size=30.0, seed=2, layout='random')
    landmarks = world.get_landmarks()

    robot = Robot(
        alpha1=0.05, alpha2=0.01, alpha3=0.01, alpha4=0.05,
        wheel_base=WHEEL_BASE, wheel_radius=WHEEL_RADIUS,
        ticks_per_rev=TICKS_PER_REV, dt=DT,
        initial_pose=INITIAL_POSE
    )

    sensor = Sensor(
        range=15.0, sigma_d=0.3, sigma_theta=0.01,
        p_dropout=0.1, p_spurious=0.015, p_glitch=0.2, bias=0.6
    )    

    n_particles = 100
    R = np.diag([0.04, 0.04, 0.02])  
    Q = np.diag([0.02, 0.01])        
    sensor_range = sensor.range
    p0 = 0.01  

    slam = FastSLAM(
        initial_pose=INITIAL_POSE,
        n_particles=n_particles,
        R=R,
        Q=Q,
        sensor_range=sensor_range,
        p0=p0
    )
    
    print(f"Particles: {n_particles}")
    print(f"Landmarks: {len(landmarks)}")
    print(f"Sensor Range: {sensor_range}m")
    print("\nStarting simulation...")

    T_steps = int(100/DT)

    estimated_trajectory = []
    errors = []
    robot_uncertainty = []
    ospa_history = []  

    plt.ion()
    fig = plt.figure(figsize=(12, 10))

    #v, omega = 1.0, 0.1

    for step in range(T_steps):
        current_time = step * DT

        if step<60:

            v, omega = get_controls(current_time, pattern='figure-8')

        elif step>=60 and step<150:
            v, omega = 1.0, 0.1
        else:
            v, omega = get_controls(current_time, pattern='figure-8')
        
        e_l, e_r = robot.step(v, omega)

        # Motion input from the noisy wheel encoders, with the same arithmetic as
        # EKF_SLAM.odometry. (Previously u = [v, omega]: the noise-free command.)
        w_l = 2 * np.pi * e_l / (TICKS_PER_REV * DT)
        w_r = 2 * np.pi * e_r / (TICKS_PER_REV * DT)
        v_odom = (w_r * WHEEL_RADIUS + w_l * WHEEL_RADIUS) / 2.0
        w_odom = (w_r * WHEEL_RADIUS - w_l * WHEEL_RADIUS) / WHEEL_BASE
        u = np.array([v_odom, w_odom])
        
        current_state = robot.ground_truth[-1]
        measurements = sensor.measure(current_state, landmarks)

        if len(measurements) > 0:
            z_array = np.array(measurements)
            slam.update(z_array, u, DT)
        else:
            slam.update(np.array([]), u, DT)

        pose_est, landmarks_est = slam.get_map_estimate()
        estimated_trajectory.append(pose_est)

        current_error = np.linalg.norm(current_state[:2] - pose_est[:2])
        errors.append(current_error)

        all_poses = np.array([p.pose for p in slam.particles])
        if len(all_poses) > 1:
            cov_matrix = np.cov(all_poses[:, :2], rowvar=False)
            uncertainty_trace = np.trace(cov_matrix)
        else:
            uncertainty_trace = 0.0
        robot_uncertainty.append(uncertainty_trace)

        if len(landmarks_est) > 0:
            ospa_val = calculate_ospa(landmarks, landmarks_est, c=5.0, p=2.0)
        else:
            ospa_val = calculate_ospa(landmarks, np.empty((0,2)), c=5.0, p=2.0)
        ospa_history.append(ospa_val)

        if step % 5 == 0:
            gt_array = np.array(robot.ground_truth)
            est_array = np.array(estimated_trajectory) if estimated_trajectory else np.array([])
            
            meas_for_plot = np.array(measurements) if len(measurements) > 0 else None

            plot_state(
                gt=gt_array,
                est=est_array,
                landmarks=landmarks,
                particles=slam.particles,
                measurements=meas_for_plot,
                show_particles=True,
                pause_time=0.01
            )
            
    print("\nSimulation complete!")

    gt_array = np.array(robot.ground_truth)
    est_array = np.array(estimated_trajectory)
    errors_arr = np.array(errors)

    final_pose, final_landmarks = slam.get_map_estimate()
    
    rmse_traj = np.sqrt(np.mean(errors_arr**2))
    lm_mean, lm_std, lm_matches, lm_missed, lm_fp = evaluate_landmarks_nn(landmarks, final_landmarks)
    final_ospa = calculate_ospa(landmarks, final_landmarks)

    print(f"\n=== Comprehensive Evaluation (FastSLAM) ===")
    print(f"Trajectory RMSE: {rmse_traj:.3f} m")
    print(f"Final OSPA Score: {final_ospa:.3f} (Lower is better)")
    print(f"Landmarks Found: {lm_matches}/{len(landmarks)}")
    print(f"False Positives: {lm_fp}")
    print(f"Avg Dist (of matches only): {lm_mean:.3f} m")
    
    plt.ioff() 
    plt.close() 

    plt.figure(figsize=(12, 10))
    plt.title(f"FastSLAM Final Result (OSPA: {final_ospa:.3f})", fontsize=14, fontweight='bold')
    
    plt.scatter(landmarks[:, 0], landmarks[:, 1], c='black', marker='x', s=150, linewidth=2.5, label='True Landmarks', zorder=5)
    
    if len(final_landmarks) > 0:
        plt.scatter(final_landmarks[:, 0], final_landmarks[:, 1], c='blue', marker='o', s=80, edgecolors='black', label='Est Landmarks', zorder=6)

    plt.plot(gt_array[:, 0], gt_array[:, 1], 'g-', linewidth=2, label='Ground Truth', zorder=3)
    plt.plot(est_array[:, 0], est_array[:, 1], 'r--', linewidth=2, label='Estimated Path', zorder=4)

    plt.legend(loc='upper right')
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    
    plot_analysis(errors, robot_uncertainty, ospa_history)
    
    print("Displaying final results...")
    plt.show()

if __name__ == "__main__":
    main()