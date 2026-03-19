import numpy as np

class Landmark:
    def __init__(self, mu, covariance, counter, landmark_id):
        self.mu = mu
        self.covariance = covariance
        self.counter = counter
        self.landmark_id = landmark_id

class Particle:
    def __init__(self, initial_pose = None):
        if initial_pose is None:
            self.pose = np.zeros(3) 
        else:
            self.pose = np.array(initial_pose, dtype=float)
        self.landmarks = []
        self.weight = 1 
        self.n_landmarks = 0

    def predict_pose(self, u, dt):
        v, w = u 
        theta = self.pose[2]

        if abs(w) < 1e-6: 
            dx = v * dt * np.cos(theta)
            dy = v * dt * np.sin(theta)
            dtheta = 0
        else:
            dx = -v/w * np.sin(theta) + v/w * np.sin(theta + w*dt)
            dy = v/w * np.cos(theta) - v/w * np.cos(theta + w*dt)
            dtheta = w*dt

        x_hat = self.pose + np.array([dx, dy, dtheta])
        x_hat[2] = self.wrap(x_hat[2])

        return x_hat

    def predict_measurement(self, landmark: Landmark, robot_pose):
       
        if robot_pose is None:
            robot_pose = self.pose

        rx, ry, rtheta = robot_pose 
        lx, ly = landmark.mu

        dx = lx - rx
        dy = ly - ry
        r = np.sqrt(dx**2 + dy**2)

        phi = np.arctan2(dy, dx) - rtheta
        phi = self.wrap(phi)

        return np.array([r, phi])
    
    def measurement_jacobian_pose(self, landmark: Landmark, robot_pose = None):

        if robot_pose is None:
            robot_pose = self.pose

        rx, ry, rtheta = robot_pose
        lx, ly = landmark.mu

        dx = lx - rx
        dy = ly - ry
        q = dx**2 + dy**2  
        r = np.sqrt(q)

        H_x = np.array([
            [-dx/r, -dy/r, 0],
            [dy/q, -dx/q, -1]
        ])

        return H_x
    
    def measurement_jacobian_landmark(self, landmark: Landmark, robot_pose = None):
        
        if robot_pose is None:
            robot_pose = self.pose

        rx, ry, rtheta = robot_pose
        lx, ly = landmark.mu

        dx = lx - rx
        dy = ly - ry
        q = dx**2 + dy**2  
        r = np.sqrt(q)

        H_m = np.array([
            [dx/r, dy/r],
            [-dy/q, dx/q]
        ])

        return H_m

    def measurement_covariance(self, landmark: Landmark, Q, robot_pose=None):
        H_m = self.measurement_jacobian_landmark(landmark, robot_pose)
        Q_j = Q + H_m @ landmark.covariance @ H_m.T

        return Q_j
    
    def proposal_distribution(self, z, landmark: Landmark, u, dt, R, Q):
        
        x_hat = self.predict_pose(u, dt)

        z_bar = self.predict_measurement(landmark, x_hat)

        H_x = self.measurement_jacobian_pose(landmark, x_hat)

        H_m = self.measurement_jacobian_landmark(landmark, x_hat)

        Q_j = Q + H_m @ landmark.covariance @ H_m.T

        Q_j_inv = np.linalg.inv(Q_j)
        R_inv = np.linalg.inv(R)
        Sigma_x = np.linalg.inv(H_x.T @ Q_j_inv @ H_x + R_inv)

        nu = z - z_bar
        nu[1] = self.wrap(nu[1])
        mu = Sigma_x @ H_x.T @ Q_j_inv @ nu + x_hat

        return mu, Sigma_x
    
    def sample_proposal(self, mu, covariance):

        self.pose = np.random.multivariate_normal(mu, covariance)
        self.pose[2] = self.wrap(self.pose[2])

    def correspondence_likelihood(self, z, landmark: Landmark, Q):

        z_hat = self.predict_measurement(landmark, self.pose)

        Q_j = self.measurement_covariance(landmark, Q, self.pose)

        nu = z - z_hat
        nu[1] = self.wrap(nu[1])

        det = np.linalg.det(2 * np.pi * Q_j)
        Q_j_inv = np.linalg.inv(Q_j)
        exponent = -0.5 * nu.T @ Q_j_inv @ nu

        pi_j = (1.0 / np.sqrt(det)) * np.exp(exponent)

        return pi_j
    
    def measurement_likelihood(self, z, landmark: Landmark, Q):

        z_hat = self.predict_measurement(landmark, self.pose)
        Q_j = self.measurement_covariance(landmark, Q, self.pose)

        nu = z - z_hat
        nu[1] = self.wrap(nu[1])

        det = np.linalg.det(2 * np.pi * Q_j)
        
        Q_j_inv = np.linalg.inv(Q_j)
        exponent = -0.5 * nu.T @ Q_j_inv @ nu

        w = (1.0 / np.sqrt(det)) * np.exp(exponent)

        return w

    
    def add_landmark(self, landmark: Landmark):
        
        self.landmarks.append(landmark)
        self.n_landmarks += 1

    def initialize_landmark(self, z, Q, landmark_id):

        r, phi = z
        rx, ry, rtheta = self.pose

        angle = phi + rtheta
        lx = rx + r * np.cos(angle)
        ly = ry + r * np.sin(angle)
        mu = np.array([lx, ly])

        H_inv = np.array([
            [np.cos(angle), -r * np.sin(angle)],
            [np.sin(angle), r * np.cos(angle)]
        ])

        covariance = H_inv @ Q @ H_inv.T

        landmark = Landmark(mu, covariance, counter=1, landmark_id=landmark_id)
        self.add_landmark(landmark)

        return landmark
    
    def get_landmark(self, landmark_id):

        for l in self.landmarks:
            if l.landmark_id == landmark_id:
                return l
            
        return None
    
    def update_landmark(self, landmark_id, z, Q):

        landmark = self.get_landmark(landmark_id)

        if landmark is None:
            print(f"Landmark {landmark_id} not found!")
            return
        
        z_hat = self.predict_measurement(landmark, self.pose)

        H_m = self.measurement_jacobian_landmark(landmark, self.pose)

        Q_j = self.measurement_covariance(landmark, Q, self.pose)

        K = landmark.covariance @ H_m.T @ np.linalg.inv(Q_j)

        nu = z - z_hat
        nu[1] = self.wrap(nu[1])
        landmark.mu = landmark.mu + K @ nu

        I = np.eye(2)
        landmark.covariance = (I - K @ H_m) @ landmark.covariance

        landmark.counter += 1

    def importance_weight(self, z, landmark, Q, R):

        z_hat = self.predict_measurement(landmark, self.pose)

        H_x = self.measurement_jacobian_pose(landmark, self.pose)
        H_m = self.measurement_jacobian_landmark(landmark, self.pose)

        L = H_x @ R @ H_x.T + H_m @ landmark.covariance @ H_m.T + Q

        nu = z - z_hat
        nu[1] = self.wrap(nu[1])

        det = np.linalg.det(2 * np.pi * L)
        L_inv = np.linalg.inv(L)
        exponent = -0.5 * nu.T @ L_inv @ nu

        w = (1.0 / np.sqrt(det)) * np.exp(exponent)

        return w
    
    def update_landmark_counters(self, observed_landmarks_ids, sensor_range):

        remove = []

        for i, landmark in enumerate(self.landmarks):

            if landmark.landmark_id in observed_landmarks_ids:
                continue

            dx = landmark.mu[0] - self.pose[0]
            dy = landmark.mu[1] - self.pose[1]
            r = np.sqrt(dx**2 + dy**2)

            if r > sensor_range:
                pass
            else:
                landmark.counter -= 1
                if landmark.counter < 0:
                    remove.append(i)

        for i in reversed(remove):
            del self.landmarks[i]
            self.n_landmarks -= 1


    def wrap(self, angle):
        return (angle + np.pi) % (2*np.pi) - np.pi