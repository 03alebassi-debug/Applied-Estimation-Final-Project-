import numpy as np 
from FastSLAM.Particle_2 import Particle, Landmark

class FastSLAM:

    def __init__(self, initial_pose, n_particles, R, Q, sensor_range, p0=0.01, f_resampling=1):
        self.initial_pose = initial_pose
        self.M = n_particles
        self.R = R
        self.Q = Q
        self.sensor_range = sensor_range
        self.p0 = p0
        self.particles = [Particle(self.initial_pose) for _ in range(n_particles)]
        self.association_threshold = 5.99

        self.f_resampling = f_resampling
        self.step_count = 0

        self.weights = np.full(n_particles, 1.0 / n_particles)
        self.resampled = True                    
        self.best_particle = self.particles[0]   
        
        self.R_inv = np.linalg.inv(R)
        self.Q_inv = np.linalg.inv(Q)
        self.det_2pi_Q = np.linalg.det(2 * np.pi * Q)
        self.sqrt_det_2pi_Q = np.sqrt(self.det_2pi_Q)

    def update(self, z, u, dt):
        if len(z) > 0:
            distances = z[:, 0]
            closest_indices = np.argsort(distances)
            z = z[closest_indices]

        if self.resampled:
            prior_weights = np.full(self.M, 1.0 / self.M)
        else:
            prior_weights = self.weights

        weights = np.zeros(self.M)

        for p in range(self.M):
            particle = self.particles[p]
            observed_landmarks = []

            if len(z) == 0:
                x_hat = particle.predict_pose(u, dt)
                noise = np.random.multivariate_normal(np.zeros(3), self.R)
                particle.pose = x_hat + noise
                particle.pose[2] = particle.wrap(particle.pose[2])
                particle.weight = 1.0

            else:
                x_hat = particle.predict_pose(u, dt)
                
                mu_proposal = x_hat.copy() 
                Sigma_proposal = self.R.copy()
                
                particle.weight = 1.0
                
                observations_with_landmarks = []
                observations_new_landmarks = []
                
                for z_i in z:
                    best_pi = self.p0
                    best_landmark = None

                    for landmark in particle.landmarks:
                        pi_j = particle.importance_weight(z_i, landmark, self.Q, self.R, x_hat)
                        if pi_j > best_pi:
                            best_pi = pi_j
                            best_landmark = landmark

                    if best_landmark is not None:
                        mu_proposal, Sigma_proposal, _, _ = particle.incremental_proposal_update(
                            z_i, best_landmark, x_hat, mu_proposal, Sigma_proposal, self.Q, self.R_inv
                        )
                        observations_with_landmarks.append((z_i, best_landmark))
                    else:
                        observations_new_landmarks.append(z_i)
                
                particle.pose = np.random.multivariate_normal(mu_proposal, Sigma_proposal)
                particle.pose[2] = particle.wrap(particle.pose[2])
                
                for z_i, landmark in observations_with_landmarks:
                    w_i = particle.importance_weight(z_i, landmark, self.Q, self.R, x_hat)
                    particle.update_landmark(landmark.landmark_id, z_i, self.Q, self.Q_inv)
                    observed_landmarks.append(landmark.landmark_id)
                    particle.weight *= w_i

                for z_new in observations_new_landmarks:
                    particle.initialize_landmark(z_new, self.Q, particle.next_landmark_id)
                    observed_landmarks.append(particle.next_landmark_id)
                    particle.next_landmark_id += 1
                    particle.weight *= self.p0

            particle.update_landmark_counters(observed_landmarks, self.sensor_range)
            weights[p] = prior_weights[p] * particle.weight

        weights_sum = weights.sum()
        if weights_sum > 0:
            weights /= weights_sum
        else:
            weights[:] = 1.0 / self.M

        self.weights = weights.copy()
        self.best_particle = self.particles[int(np.argmax(weights))]

        self.step_count += 1
        if self.step_count % self.f_resampling != 0:
            self.resampled = False
            return

        indices = np.random.choice(self.M, size=self.M, p=weights, replace=True)

        new_particles = [self.copy_particle(self.particles[i]) for i in indices]
        for particle in new_particles:
            particle.weight = 1.0

        self.particles = new_particles
        self.resampled = True

    def copy_particle(self, particle):
        new_particle = Particle(particle.pose.copy())
        new_particle.weight = particle.weight
        new_particle.n_landmarks = particle.n_landmarks
        new_particle.next_landmark_id = particle.next_landmark_id

        for landmark in particle.landmarks:
            new_landmark = Landmark(
                mu=landmark.mu.copy(),
                covariance=landmark.covariance.copy(), 
                counter=landmark.counter,
                landmark_id=landmark.landmark_id
            )
            new_particle.landmarks.append(new_landmark)

        return new_particle
        
    def get_best_particle(self):
        return self.best_particle

    def get_map_estimate(self):

        poses = np.array([p.pose for p in self.particles])

        x_est = np.mean(poses[:, 0])
        y_est = np.mean(poses[:, 1])
        
        sin_theta = np.mean(np.sin(poses[:, 2]))
        cos_theta = np.mean(np.cos(poses[:, 2]))
        theta_est = np.arctan2(sin_theta, cos_theta)
        
        pose = np.array([x_est, y_est, theta_est])

        best = self.best_particle
        landmarks = np.array([lm.mu for lm in best.landmarks]) if best.landmarks else np.array([])

        return pose, landmarks