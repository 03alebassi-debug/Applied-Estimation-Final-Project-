import numpy as np
import matplotlib.pyplot as plt
from Simulation.World import World
from Simulation.Robot import Robot
from Simulation.Sensor import Sensor
from FastSLAM.FastSLAM_2 import FastSLAM
from FastSLAM.Visualization import plot_state

DT = 0.5
WHEEL_BASE = 0.5
WHEEL_RADIUS = 0.1
TICKS_PER_REV = 360
INITIAL_POSE = (2.0, 2.0, 0.0)

def main():
    world = World(n_landmarks=10, size=20.0, seed=2)
    landmarks = world.get_landmarks()

    robot = Robot(
        alpha1=0.05, alpha2=0.01, alpha3=0.01, alpha4=0.05,
        wheel_base=WHEEL_BASE, wheel_radius=WHEEL_RADIUS,
        ticks_per_rev=TICKS_PER_REV, dt=DT,
        initial_pose=INITIAL_POSE
    )

    sensor = Sensor(
        range=15.0, sigma_d=0.2, sigma_theta=0.01,
        p_dropout=0, p_spurious=0, p_glitch=0, bias=0
    )    

    n_particles = 100
    R = np.diag([0.04, 0.04, 0.02])  
    Q = np.diag([0.25, 0.06])         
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
    print(f"Time Interval: {DT}s")
    print("\nStarting simulation...")

    v, omega = 1.0, 0.1
    T_steps = int(100/DT)

    estimated_trajectory = []

    plt.ion()
    fig = plt.figure(figsize=(12, 10))

    for step in range(T_steps):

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

        pose_est, landmark_est = slam.get_map_estimate()
        estimated_trajectory.append(pose_est)

        if step % 5 == 0:
            gt_array = np.array(robot.ground_truth)
            est_array = np.array(estimated_trajectory) if estimated_trajectory else np.array([])

            plot_state(
                gt=gt_array,
                est=est_array,
                landmarks=landmarks,
                particles=slam.particles,
                measurements=measurements,
                show_particles=True,
                pause_time=0.01
            )
            
            print(f"Step {step+1}/{T_steps} - Error: {np.linalg.norm(current_state[:2] - pose_est[:2]):.3f}m")
    
    print("\nSimulation complete!")

    gt_array = np.array(robot.ground_truth)
    est_array = np.array(estimated_trajectory)
    
    errors = np.linalg.norm(gt_array[:, :2] - est_array[:, :2], axis=1)
    

    final_pose, final_landmarks = slam.get_map_estimate()
    
    print(f"\n=== Final Statistics ===")
    print(f"Mean position error: {errors.mean():.3f}m")
    print(f"Max position error: {errors.max():.3f}m")
    print(f"Final position error: {errors[-1]:.3f}m")
    print(f"Landmarks detected: {len(final_pose)}/{len(landmarks)}")
    
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()