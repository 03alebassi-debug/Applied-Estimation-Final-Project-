import numpy as np 
from scipy.linalg import block_diag
import matplotlib.pyplot as plt

class EKF_SLAM:
    def __init__(self, dt, E, R, B, R_motion_noise, Q_measurement_noise, add_landmark_threshold,
                 alpha=13.82):
        self.mu = np.zeros(3)
        self.Sigma = np.zeros((3,3))

        self.dt = dt
        self.E = E
        self.R = R
        self.B = B
        self.R_motion_noise = R_motion_noise
        self.Q_measurement_noise = Q_measurement_noise


        self.map_landmarks = {} 
        self.candidates = {} 
        self.next_id = 0

        self.alpha = alpha 
        self.add_landmark_threshold = add_landmark_threshold
        
        self.number_of_landmarks = 0

    def odometry(self, E_l, E_r, mu_prev):
        w_l = 2 * np.pi * E_l / (self.E * self.dt)
        w_r = 2 * np.pi * E_r / (self.E * self.dt)

        w = (w_r * self.R - w_l * self.R) / self.B
        v = (w_r * self.R + w_l * self.R) / 2

        dx = v * self.dt * np.cos(mu_prev[2])
        dy = v * self.dt * np.sin(mu_prev[2])
        dtheta = w * self.dt

        return v, w, dx, dy, dtheta
    
    def prediction(self, v, u):
        G = np.array([
            [1, 0, -np.sin(self.mu[2]) * v * self.dt],
            [0, 1,  np.cos(self.mu[2]) * v * self.dt],
            [0, 0, 1]
        ])

        self.mu[:3] += u
        self.mu[2] = self.wrap(self.mu[2])

        self.Sigma[:3, :3] = G @ self.Sigma[:3, :3] @ G.T + self.R_motion_noise
        self.Sigma[:3, 3:] = G @ self.Sigma[:3, 3:]
        self.Sigma[3:, :3] = self.Sigma[:3, 3:].T
        self.Sigma = (self.Sigma + self.Sigma.T) / 2 



    def measurement_model(self, mu_bar, landmark_id, use_candidates=False):
        if use_candidates:
            landmark_dict = self.candidates
        else:
            landmark_dict = self.map_landmarks

        s_idx_or_pos = landmark_dict[landmark_id]

        if not use_candidates:
            dx = mu_bar[s_idx_or_pos] - mu_bar[0]
            dy = mu_bar[s_idx_or_pos+1] - mu_bar[1]
        else:
            dx = s_idx_or_pos[0][0] - mu_bar[0]
            dy = s_idx_or_pos[0][1] - mu_bar[1]

        q = dx**2 + dy**2

        r = np.sqrt(q).item()
        bearing = (np.atan2(dy, dx) - mu_bar[2]).item()
        bearing = self.wrap(bearing)
        
        return r, bearing 
    
    def jacobian_H(self, mu_bar, landmark_id, use_candidates=False):
        n = len(self.mu) 
        H = np.zeros((2, n))

        if use_candidates:
            pose = self.candidates[landmark_id][0] 
            dx = (pose[0] - mu_bar[0]).item()
            dy = (pose[1] - mu_bar[1]).item()
        else:
            s_idx = self.map_landmarks[landmark_id]
            dx = (mu_bar[s_idx] - mu_bar[0]).item()
            dy = (mu_bar[s_idx+1] - mu_bar[1]).item()

        q = dx**2 + dy**2
        sqrt_q = np.sqrt(q)

        H[0, 0:3] = [-dx / sqrt_q, -dy / sqrt_q, 0]
        H[1, 0:3] = [dy / q, -dx / q, -1]

        if not use_candidates:
            H[0, s_idx:s_idx+2] = [dx / sqrt_q, dy / sqrt_q]
            H[1, s_idx:s_idx+2] = [-dy / q, dx / q]

        return H
  
    def data_association(self, z):
        associations = np.full((len(z), 4), None)

        matched_count = 0
        candidate_count = 0

        for i, (r_i, theta_i) in enumerate(z):
            lb = np.inf
            c_best = None
            best_is_candidate = False
            nu_best = None 
            psi_best = None 

            new = np.array([self.mu[0] + r_i * np.cos(theta_i + self.mu[2]),
                                    self.mu[1] + r_i * np.sin(theta_i + self.mu[2]),
                                    self.next_id]) 

            for j in self.map_landmarks.keys():
                range_j, bearing_j = self.measurement_model(self.mu, j)
                z_hat_j = np.array([[range_j], [bearing_j]])
                H_j = self.jacobian_H(self.mu, j)

                psi_j = H_j @ self.Sigma @ H_j.T + self.Q_measurement_noise

                z_i_clean = np.array([z[i][0], z[i][1]], dtype=float).reshape(-1, 1)

                nu_j = z_i_clean - z_hat_j
                nu_j[1] = self.wrap(nu_j[1])

                pi_j = nu_j.T @ np.linalg.inv(psi_j) @ nu_j 
                pi_j = pi_j.item()

                if pi_j < lb:
                    lb = pi_j
                    c_best = j
                    H_best = H_j
                    nu_best = nu_j 
                    psi_best = psi_j
            
            for k in self.candidates.keys():
                
                range_k, bearing_k = self.measurement_model(self.mu, k, use_candidates=True)
                z_hat_k = np.array([[range_k], [bearing_k]])
                H_k = self.jacobian_H(self.mu, k, use_candidates=True)

                psi_k = H_k @ self.Sigma @ H_k.T + self.Q_measurement_noise

                z_i_clean = np.array([z[i][0], z[i][1]], dtype=float).reshape(-1, 1)

                nu_k = z_i_clean - z_hat_k
                nu_k[1] = self.wrap(nu_k[1])
                nu_k = nu_k.reshape(2, 1)

                pi_k = nu_k.T @ np.linalg.inv(psi_k) @ nu_k
                pi_k = pi_k.item()

                if pi_k < lb:
                    lb = pi_k
                    c_best = k
                    best_is_candidate = True 
                    nu_best = nu_k 
                    psi_best = psi_k
                    z_save = z[i]

            if lb > self.alpha:
                self.create_new_candidate(new) 
                c_best = self.next_id - 1
                best_is_candidate = True 
                nu_best = None 
                psi_best = None

            elif best_is_candidate:
                land = self.candidates[c_best]
                land[1] +=1

                if land[1] >= self.add_landmark_threshold:
                    self.add_landmark(c_best, z_save)
                    best_is_candidate = False 
            
            associations[i][0] = c_best
            associations[i][1] = best_is_candidate
            associations[i][2] = nu_best
            associations[i][3] = psi_best

            if lb <= self.alpha and not best_is_candidate:
                matched_count += 1
            else:
                candidate_count += 1

        return associations

    def create_new_candidate(self, landmark):
        pose = np.array([landmark[0], landmark[1]])
        n_associations = 1

        self.candidates[self.next_id] = [pose, n_associations]

        self.next_id += 1
        

    def add_landmark(self, landmark_ID, z):
        mu_landmark = self.candidates[landmark_ID][0]
        r = z[0]
        phi = z[1]
        theta = self.mu[2]

        Gx = np.array([
            [1, 0, -r * np.sin(theta + phi)],
            [0, 1,  r * np.cos(theta + phi)]
        ])

        Gz = np.array([
            [np.cos(theta + phi), -r * np.sin(theta + phi)],
            [np.sin(theta + phi),  r * np.cos(theta + phi)]
        ])

        current_size = len(self.mu)
        mu_new = np.zeros(current_size + 2)
        mu_new[:current_size] = self.mu
        mu_new[current_size:] = mu_landmark
        self.mu = mu_new

        size_old = self.Sigma.shape[0]

        Sigma_new_row = Gx @ self.Sigma[:3, :]

        Sigma_ll = Gx @ self.Sigma[:3, :3] @ Gx.T + Gz @ self.Q_measurement_noise @ Gz.T

        Sigma_new = np.zeros((size_old + 2, size_old + 2))
        Sigma_new[:size_old, :size_old] = self.Sigma
        Sigma_new[size_old:, :size_old] = Sigma_new_row
        Sigma_new[:size_old, size_old:] = Sigma_new_row.T
        Sigma_new[size_old:, size_old:] = Sigma_ll

        self.Sigma = (Sigma_new + Sigma_new.T) / 2

        self.map_landmarks[landmark_ID] = current_size
        self.number_of_landmarks += 1

        del self.candidates[landmark_ID]

    def update(self, associations):
        H_list = []
        nu_list = []
        R_list = []

        for i in range(len(associations)):
            landmark_id = associations[i][0]
            is_candidate = associations[i][1]
            nu_i = associations[i][2]

            if is_candidate or nu_i is None:
                continue

            H_i = self.jacobian_H(self.mu, landmark_id)

            H_list.append(H_i)
            nu_list.append(nu_i) 
            R_list.append(self.Q_measurement_noise)

        if not H_list:
            return 

        Hs = np.vstack(H_list)              
        nus = np.vstack(nu_list)            
        R_batch = block_diag(*R_list)      

        S = Hs @ self.Sigma @ Hs.T + R_batch

        K = self.Sigma @ Hs.T @ np.linalg.inv(S)

        trace_before = np.trace(self.Sigma[:3, :3])

        self.mu += (K @ nus).flatten()
        self.mu[2] = self.wrap(self.mu[2]) 

        I = np.eye(len(self.mu))
        term = I - K @ Hs
        self.Sigma = term @ self.Sigma @ term.T + K @ R_batch @ K.T

        self.Sigma = (self.Sigma + self.Sigma.T) / 2
        trace_after = np.trace(self.Sigma[:3, :3])

        if trace_before - trace_after < 0:
            print(f"Warning: Uncertainty INCREASED during update (Check Q_noise or Associations)")

        
    def wrap(self, angle):
        return (angle + np.pi) % (2*np.pi) - np.pi