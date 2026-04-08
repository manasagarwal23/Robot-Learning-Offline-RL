####################################
#      YOU MAY EDIT THIS FILE      #
# ALL OF YOUR CODE SHOULD GO HERE  #
####################################

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import constants
from graphics import VisualisationLine

# Hyperparameters

# Demos
NUM_DEMOS = 2
DEMO_LENGTH = 60     
MONEY_BUFFER = 1      

# Data collection after demos
TARGET_EXPLORE_STEPS = 3000
EXPLORE_NOISE_FRAC = 0.2     
RESET_EVERY = 500      

# Training steps
BC_EPOCHS = 25
DYN_EPOCHS = 40
BC_BATCH = 128
DYN_BATCH = 128
LR = 1e-3
HIDDEN = 64

GOAL_TAIL = 12  # last N observations of each demo

# CEM hyperparameters
MPC_HORIZON = 10
MPC_PATHS = 128
MPC_ITERS = 3
MPC_ELITES = 24

# CEM distribution
INIT_STD_FRAC = 0.35
MIN_STD_FRAC = 0.08

# Penalise thrashing
ACT_PENALTY = 0.03
SMOOTH_PENALTY = 0.06

# Stuck detection and escape 
STUCK_PATIENCE = 8
STUCK_THRESHOLD = 4e-4
ESCAPE_STEPS = 7

# OOD penalty
OOD_REF_MAX = 512          
OOD_LAMBDA = 0.2         
OOD_CLIP = 2.0            

# Planner stagnation escape
PLAN_STUCK_PATIENCE = 10
PLAN_IMPROVE_EPS = 1e-3
ESCAPE_WIDEN_STEPS = 6
ESCAPE_STD_MULT = 2.5
ESCAPE_PATH_MULT = 1.5  

# Networks

class PolicyNet(nn.Module):
    """Behaviour cloning policy: obs -> action"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(constants.OBSERVATION_DIMENSION, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, constants.ACTION_DIMENSION),
            nn.Tanh()
        )

    def forward(self, obs):
        return self.net(obs) * constants.MAX_ACTION_MAGNITUDE

class DynamicsNet(nn.Module):
    """Dynamics Network: (obs, action) -> (delta_obs) , predicts change in observation"""
    def __init__(self):
        super().__init__()
        in_dim = constants.OBSERVATION_DIMENSION + constants.ACTION_DIMENSION
        self.net = nn.Sequential(
            nn.Linear(in_dim, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, constants.OBSERVATION_DIMENSION)
        )

    def forward(self, obs, action):
        x = torch.cat([obs, action], dim=-1)
        return self.net(x)


# Robot class

class Robot:

    def __init__(self):
        self.environment = None
        self.visualisation_lines = []
  
        self.rng = np.random.default_rng()
        self.best_goal_obs = None
        self.best_goal_dist = float("inf")
        
        # Networks
        self.policy = PolicyNet()
        self.dynamics = DynamicsNet()
        self.policy_opt = optim.Adam(self.policy.parameters(), lr=LR)
        self.dyn_opt = optim.Adam(self.dynamics.parameters(), lr=LR)
        self.mse = nn.MSELoss()

        # Flags
        self.policy_trained = False
        self.dynamics_trained = False

        # Buffers
        self.demo_obs = []
        self.demo_actions = []

        self.trans_obs = []
        self.trans_actions = []
        self.trans_next_obs = []

        # Goal observation 
        self.goal_obs = None

        # States
        self.phase = "need_reset_for_demo"
        self.demo_count = 0
        self.explore_steps = 0
        self.steps_since_reset = 0

        # Detecting if robot is stuck
        self._obs_hist = []
        self._escape_left = 0

        # OOD reference set
        self.ood_ref = None

        # Stagnation detection for planner
        self._prev_obs = None 
        self._no_improve = 0
        self._escape_plan_left = 0
    
    # Training action
    def training_action(self, obs, money):

        if money is not None and money < MONEY_BUFFER:
            if (not self.policy_trained) and len(self.demo_obs) > 20:
                self._train_bc()
            if (not self.dynamics_trained) and len(self.trans_obs) > 80:
                self._train_dynamics()
            return 4, None

        # Reset before demo to have more initial states
        if self.phase == "need_reset_for_demo":
            # If first DEMO, then no reset
            if self.demo_count == 0:
                self.phase = "request_demo"
                return 3, DEMO_LENGTH

            # Subsequent demos, reset between demos
            if self.demo_count < NUM_DEMOS:
                if money is None or money >= constants.COST_PER_RESET + MONEY_BUFFER:
                    self.phase = "request_demo_after_reset"
                    return 2, None
                else:
                    self.phase = "train_then_explore"
            else:
                self.phase = "train_then_explore"

        # Request demo - either first demo or after reset
        if self.phase == "request_demo" or self.phase == "request_demo_after_reset":

            if self.demo_count < NUM_DEMOS:
                demo_cost = constants.COST_PER_DEMO + DEMO_LENGTH * constants.COST_PER_DEMO_STEP

                if money is None or money >= demo_cost + MONEY_BUFFER:
                    return 3, DEMO_LENGTH
                else:
                    self.phase = "train_then_explore"
            else:
                self.phase = "train_then_explore"

        if self.phase == "post_demo_train":
            self._train_bc()
            self.policy_trained = True
    
            if len(self.trans_obs) > 50:
                self._train_dynamics()
                self.dynamics_trained = True
            self.phase = "need_reset_for_demo"
            return 1, self._bc_action(obs, noise_frac=0.15)

        if self.phase == "train_then_explore":

            if (not self.policy_trained) and len(self.demo_obs) > 20:
                self._train_bc()
                self.policy_trained = True
            if (not self.dynamics_trained) and len(self.trans_obs) > 80:
                self._train_dynamics()
                self.dynamics_trained = True
            self.phase = "explore"
            #return 2, None 
            
        # Exploration: BC with noise to diversify dynamics dataset
        if self.phase == "explore":
            if self.explore_steps >= TARGET_EXPLORE_STEPS:
                if len(self.trans_obs) > 80:
                    self._train_dynamics()
                    self.dynamics_trained = True
                return 4, None

            # Reset between exploration for more coverage
            if self.steps_since_reset >= RESET_EVERY:
                self.steps_since_reset = 0
                if money is None or money >= constants.COST_PER_RESET + MONEY_BUFFER:
                    return 2, None

            self.explore_steps += 1
            self.steps_since_reset += 1

            if self.explore_steps % 200 == 0 and len(self.trans_obs) > 80:
                self._train_dynamics()
                self.dynamics_trained = True

            if self.policy_trained:
                action = self._bc_action(obs, noise_frac=EXPLORE_NOISE_FRAC)
                return 1, action
            return 1, self._random_action()

        return 4, None

    # Testing action
    def testing_action(self, obs):

        obs = np.asarray(obs, dtype=np.float32)

        if not (self.policy_trained and self.dynamics_trained and self.goal_obs is not None):
            return self._bc_action(obs, noise_frac=0.0) if self.policy_trained else self._random_action()

        # Build OOD reference set
        self._maybe_build_ood_ref()

        # In escape mode, widen CEM search
        escape_mode = (self._escape_plan_left > 0)
        action, plan_cost = self._mpc_action(obs, escape_mode=escape_mode)

        # Stagnation detection
        if self._prev_obs is not None:
            obs_delta = np.linalg.norm(obs - self._prev_obs)
            # robot barely moved, likely stuck
            if obs_delta < STUCK_THRESHOLD:   
                self._no_improve += 1
            else:
                self._no_improve = 0 
        
        self._prev_obs = obs.copy()    

        # Escape if not improving
        if self._no_improve >= PLAN_STUCK_PATIENCE:
            self._escape_plan_left = ESCAPE_WIDEN_STEPS
            self._no_improve = 0

        if self._escape_plan_left > 0:
            self._escape_plan_left -= 1

        return action

    # Callbacks from robot-learning environment
    def receive_transition(self, obs, action, next_obs, distance_to_goal):
        self.trans_obs.append(np.asarray(obs, dtype=np.float32))
        self.trans_actions.append(np.asarray(action, dtype=np.float32))
        self.trans_next_obs.append(np.asarray(next_obs, dtype=np.float32))

        # Update best goal observation if we get closer to the goal
        if distance_to_goal is not None and distance_to_goal < self.best_goal_dist:
            self.best_goal_dist = float(distance_to_goal)
            self.best_goal_obs = np.asarray(next_obs, dtype=np.float32).copy()
            if distance_to_goal < 0.15:
                self.goal_obs = self.best_goal_obs 

    def receive_demo(self, demo):
        # Storing demo for BC
        for o, a in demo:
            self.demo_obs.append(np.asarray(o, dtype=np.float32))
            self.demo_actions.append(np.asarray(a, dtype=np.float32))

        # Building (obs, action, next_obs) transitions from demo for dynamics training
        for i in range(len(demo) - 1):
            o = np.asarray(demo[i][0], dtype=np.float32)
            a = np.asarray(demo[i][1], dtype=np.float32)
            n = np.asarray(demo[i + 1][0], dtype=np.float32)
            self.trans_obs.append(o)
            self.trans_actions.append(a)
            self.trans_next_obs.append(n)

        # Update goal observation target from tail of demo, though it gets updated during exploration if robot gets closer to goal
        tail = np.stack([np.asarray(o, np.float32) for (o, a) in demo[-GOAL_TAIL:]])
        goal = np.median(tail, axis=0)
        disp = float(np.mean(np.linalg.norm(tail - goal[None, :], axis=1)))

        # store and pick best goal across demos
        if not hasattr(self, "_best_goal_disp"):
            self._best_goal_disp = float("inf")

        if disp < self._best_goal_disp:
            self._best_goal_disp = disp
            self.goal_obs = goal

        self.demo_count += 1

        # After receiving a demo, we return to await_demo phase
        self.phase = "post_demo_train"


    # Helper functions
    def _random_action(self):
        """Random action for exploration"""
        max_a = float(constants.MAX_ACTION_MAGNITUDE)
        v = self.rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
        n = float(np.linalg.norm(v)) + 1e-8
        v = v / n
        return (v * max_a).astype(np.float32)

    def _bc_action(self, obs, noise_frac=0.0):
        """Get action from BC policy, with optional noise for exploration"""
        obs_t = torch.tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            a = self.policy(obs_t).squeeze(0).cpu().numpy()

        if noise_frac > 0:
            a = a + self.rng.normal(
                0.0, noise_frac * float(constants.MAX_ACTION_MAGNITUDE), size=(2,)
            ).astype(np.float32)

        max_a = float(constants.MAX_ACTION_MAGNITUDE)
        return np.clip(a, -max_a, max_a).astype(np.float32)

    def _maybe_build_ood_ref(self):
        """Build OOD reference from transitions"""
        if self.ood_ref is not None:
            return
        if len(self.trans_obs) < 50:
            return
        M = min(OOD_REF_MAX, len(self.trans_obs))
        idx = self.rng.choice(len(self.trans_obs), size=M, replace=False)
        ref = np.stack([self.trans_obs[i] for i in idx]).astype(np.float32)
        self.ood_ref = torch.tensor(ref, dtype=torch.float32) 
  
    # Training functions
 
    def _train_bc(self):
        if len(self.demo_obs) < 10:
            return
        X = torch.tensor(np.stack(self.demo_obs), dtype=torch.float32)
        Y = torch.tensor(np.stack(self.demo_actions), dtype=torch.float32)

        n = X.shape[0]
        for _ in range(BC_EPOCHS):
            idx = torch.randint(0, n, (min(BC_BATCH, n),))
            xb, yb = X[idx], Y[idx]
            pred = self.policy(xb)
            loss = self.mse(pred, yb)
            self.policy_opt.zero_grad()
            loss.backward()
            self.policy_opt.step()

    def _train_dynamics(self):
        if len(self.trans_obs) < 20:
            return
        O = torch.tensor(np.stack(self.trans_obs), dtype=torch.float32)
        A = torch.tensor(np.stack(self.trans_actions), dtype=torch.float32)
        N = torch.tensor(np.stack(self.trans_next_obs), dtype=torch.float32)
        delta = N - O

        n = O.shape[0]
        for _ in range(DYN_EPOCHS):
            idx = torch.randint(0, n, (min(DYN_BATCH, n),))
            ob, ab, db = O[idx], A[idx], delta[idx]
            pred = self.dynamics(ob, ab)
            loss = self.mse(pred, db)
            self.dyn_opt.zero_grad()
            loss.backward()
            self.dyn_opt.step()

    # CEM planner to get action at test time, with escape mode for wider exploration if robot is stuck
    def _mpc_action(self, obs, escape_mode=False):
        device = torch.device("cpu")
        max_a = float(constants.MAX_ACTION_MAGNITUDE)

        obs0 = torch.tensor(obs, dtype=torch.float32, device=device)  
        goal = torch.tensor(self.goal_obs, dtype=torch.float32, device=device)

        # initialise from BC
        with torch.no_grad():
            a0 = self.policy(obs0.unsqueeze(0)).squeeze(0).to(device) 
        act_mean = a0.unsqueeze(0).repeat(MPC_HORIZON, 1)          

        # escape widens exploration
        std_frac = INIT_STD_FRAC * (ESCAPE_STD_MULT if escape_mode else 1.0)
        act_std = torch.ones_like(act_mean) * (std_frac * max_a)
        min_std = MIN_STD_FRAC * max_a

        paths = int(MPC_PATHS * (ESCAPE_PATH_MULT if escape_mode else 1.0))
        paths = max(MPC_PATHS, paths)

        def ood_distance(curr_batch):
            if self.ood_ref is None:
                return torch.zeros((curr_batch.shape[0],), device=device)
            ref = self.ood_ref.to(device)
            d2 = torch.sum((curr_batch.unsqueeze(1) - ref.unsqueeze(0)) ** 2, dim=2)
            dmin = torch.sqrt(torch.min(d2, dim=1).values + 1e-8)
            return torch.clamp(dmin, max=OOD_CLIP)

        best_cost = None

        with torch.no_grad():
            for _ in range(MPC_ITERS):
                noise = torch.randn(paths, MPC_HORIZON, 2, device=device)
                actions = act_mean.unsqueeze(0) + act_std.unsqueeze(0) * noise
                actions = actions.clamp(-max_a, max_a)

                curr = obs0.unsqueeze(0).repeat(paths, 1)   
                total_cost = torch.zeros((paths,), device=device)

                prev_a = None
                for t in range(MPC_HORIZON):
                    a = actions[:, t, :]               
                    delta = self.dynamics(curr, a)
                    curr = curr + delta

                    total_cost += torch.norm(curr - goal.unsqueeze(0), dim=1)

                    # OOD penalty
                    total_cost += OOD_LAMBDA * ood_distance(curr)

                    total_cost += ACT_PENALTY * torch.sum(a * a, dim=1)

                    if prev_a is not None:
                        da = a - prev_a
                        total_cost += SMOOTH_PENALTY * torch.sum(da * da, dim=1)
                    prev_a = a

                elite_idx = torch.argsort(total_cost)[:MPC_ELITES]
                elite = actions[elite_idx]            

                act_mean = elite.mean(dim=0)
                act_std = elite.std(dim=0).clamp(min=min_std)

                best_cost = float(total_cost[elite_idx[0]].cpu().item())

        return act_mean[0].cpu().numpy().astype(np.float32), best_cost