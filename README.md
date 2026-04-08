# Robot Learning: Model-Based Offline RL & CEM Planning

*This project was developed for the Robot Learning(COMP70067) coursework at Imperial College London.*

## Project Overview
This repository contains a hybrid reinforcement learning and imitation learning algorithm designed to navigate a 2D simulated robot through an unknown environment to a target destination. 

The core algorithmic challenge was to efficiently learn a control policy under a strict "financial" budget (simulating real world data collection costs). To achieve this, the project combines **Behavioural Cloning (BC)** to bootstrap early exploration and **Model-Based Offline Reinforcement Learning** to learn the environment's dynamics, coupled with a **Cross-Entropy Method (CEM)** planner for execution.

> **Note on Contributions:** The 2D simulation environment, graphics, and base framework were provided by the university. **My primary contribution is the algorithmic logic and neural network architecture contained entirely within `robot.py`.**

## Methodology & Algorithm Architecture

The algorithm operates in distinct phases to maximize sample efficiency:

1. **Imitation Learning (Behavioural Cloning):**
   * Collects a small number of expert demonstrations.
   * Trains a Behavioural Cloning (BC) policy via supervised learning to establish a baseline understanding of the observation-action space.
2. **Exploration & Dynamics Modeling:**
   * Rolls out the BC policy with added Gaussian noise to explore the environment and collect transition data `(o_t, a_t, o_t+1)`.
   * Trains a neural network dynamics model to predict state transitions `Δo_t`.
3. **Model Predictive Control (CEM Planner):**
   * At test time, actions are determined using a Cross-Entropy Method (CEM) planner with a receding horizon.
   * **Out-of-Distribution (OOD) Penalty:** Integrated an OOD penalty into the cost function to prevent the CEM planner from exploiting erroneous predictions in regions of the state space not covered by the replay buffer.

## Repository Structure
* `robot.py`: **[Core Contribution]** Contains the PyTorch implementation of the Behavioural Cloning network, the Dynamics Model, and the CEM planning logic.
* `robot-learning.py`: The main execution script that bridges the robot's "brain" with the environment.(Provided by Imperial College).
* `environment.py` & `graphics.py`: The 2D simulation physics and PyGame rendering engine (Provided by Imperial College).
* `Robot_Learning_Algo_Description.pdf`: A short technical report detailing the hyperparameter tuning, loss curves, and architectural decisions.

## How to Run
pip install -r requirements.txt
python robot-learning.py

The simulation generates a random environment and obstacle course based on a procedural seed. To test the algorithm's robustness across different layouts, you can modify the `SEED` variable inside `config.py`:
* `SEED = int(time.time())` (Default: A completely new environment every run)
* `SEED = 42` (Or any fixed integer: Creates a repeatable, static environment)