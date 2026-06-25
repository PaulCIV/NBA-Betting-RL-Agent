# NBA Betting Reinforcement Learning Agent

![Python](https://img.shields.io/badge/Python-3.x-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-Reinforcement%20Learning-EE4C2C)
![Reinforcement Learning](https://img.shields.io/badge/Reinforcement-Learning-success)
![Gymnasium](https://img.shields.io/badge/Custom-RL%20Environment-orange)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-blue)
![License](https://img.shields.io/badge/License-MIT-blue)

A reinforcement learning framework for sequential sports betting that learns bankroll allocation strategies using historical NBA statistics, betting odds, and custom environment design.

# Overview

This project explores whether reinforcement learning can learn profitable long-term betting strategies from historical NBA data.

Rather than predicting game winners directly, the project formulates sports betting as a sequential decision-making problem where an agent must repeatedly decide how to allocate a limited bankroll across available games while maximizing long-term returns.

The project includes the complete reinforcement learning workflow:

- Historical NBA data collection
- Betting odds integration
- Feature engineering
- Custom RL environment
- Bankroll simulation
- Reinforcement learning training
- Baseline comparison
- Performance evaluation

# Motivation

Many prediction models evaluate individual games independently.

Sports betting, however, is inherently sequential.

Every decision affects the available bankroll for future decisions, making reinforcement learning a natural framework for optimizing long-term performance rather than maximizing individual prediction accuracy.

This project investigates whether learned policies can outperform random or heuristic betting strategies over an entire NBA season.

# Features

## Data Pipeline

- Historical NBA game collection
- Betting odds integration
- Rolling team statistics
- Automated preprocessing
- Feature engineering
- Dataset merging

## Reinforcement Learning Environment

Custom environment including:

- Dynamic bankroll management
- Daily betting windows
- Multiple games per timestep
- Reward based on bankroll growth
- Episode simulation across seasons
- Terminal conditions

## Feature Engineering

The environment incorporates numerous basketball features, including:

- Team performance statistics
- Rolling averages
- Historical game trends
- Betting odds
- Win/loss history
- Team matchup information

## Agent Training

The framework supports experimentation with multiple reinforcement learning algorithms.

Examples include:

- Deep Q-Network (DQN)
- Double DQN
- Soft Actor-Critic (SAC)

The modular environment allows additional RL algorithms to be integrated with minimal modification.

# Technology Stack

## Machine Learning

- PyTorch

## Data Processing

- Pandas
- NumPy

## Reinforcement Learning

- Custom OpenAI Gym-style environment

## Data Sources

- Historical NBA statistics
- Betting odds datasets

# Architecture

```text
             Historical NBA Data
                     │
                     ▼
          Betting Odds Integration
                     │
                     ▼
            Feature Engineering
                     │
                     ▼
       Custom Reinforcement Learning
              Environment
                     │
        ┌────────────┴────────────┐
        │                         │
        ▼                         ▼
   Random Baseline          RL Agent
        │                         │
        └────────────┬────────────┘
                     ▼
            Bankroll Evaluation
                     │
                     ▼
         Profitability Comparison
```

# Reinforcement Learning Design

The environment models sports betting as a sequential optimization problem.

## State

Each observation includes engineered information describing the current betting slate, historical team performance, and additional statistical features used by the learning agent.

## Actions

The agent determines how to allocate available bankroll across games.

Possible decisions include:

- No bet
- Single-game wagers
- Multiple simultaneous wagers
- Variable bankroll allocation

## Reward

The reward function is based on changes in bankroll following completed games.

Rather than maximizing prediction accuracy, the objective is maximizing cumulative long-term profit.

# Experimental Workflow

The project follows the standard reinforcement learning pipeline:

```text
Historical Data
        │
        ▼
Feature Engineering
        │
        ▼
Environment Simulation
        │
        ▼
Agent Training
        │
        ▼
Policy Evaluation
        │
        ▼
Performance Comparison
```

# Challenges

Key engineering challenges included:

- Designing a realistic reinforcement learning environment
- Integrating historical statistics with betting odds
- Engineering meaningful rolling features
- Simulating bankroll dynamics
- Balancing exploration versus exploitation
- Evaluating learned strategies against appropriate baselines

# Lessons Learned

This project reinforced several important reinforcement learning concepts:

- Environment design is often more important than model selection.
- Reward functions strongly influence learned behavior.
- Sequential decision problems differ fundamentally from supervised prediction.
- Feature engineering remains important even in reinforcement learning.
- Real-world financial optimization introduces significant uncertainty and stochasticity.

# Future Improvements

Potential future enhancements include:

- Additional reinforcement learning algorithms
- Larger historical datasets
- Live betting integration
- Risk-sensitive reward functions
- Portfolio optimization techniques
- Bayesian uncertainty estimation
- Automated hyperparameter tuning
- Multi-season evaluation

# Project Status

Completed as a reinforcement learning research project investigating sequential decision-making, custom environment design, and long-term bankroll optimization using historical NBA data and betting markets.
