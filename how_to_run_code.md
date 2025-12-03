# PA230 - Tournament in Reinforcement Learning
```bash
source ~/.virtualenvs/Reinforcement-learning/bin/activate
```
# Lunar Lander 
## Exploration
```bash
python3 exploration/watch_landing_heuristic.py
python3 exploration/play_lander.py
```
## Train and evaluate
### Track 1
```bash
python3 Training/track1_dqn/train_dqn.py
python3 eval.py --track 0 --load_path Training/track1_dqn/agent
```
### Track 2
```bash
python3 Training/track2_policy_gradients/train_pg.py
python3 eval.py --track 1 --load_path Training/track2_policy_gradients/agent  
```
## Visualizations
```bash
python3 visualization/lander_heatmap.py --track 0 --load_path Training/track1_dqn/odevzdany_agent1
python3 visualization/lander_heatmap.py --track 1 --load_path Training/track2_policy_gradients/odevzdany_agent
python3 visualization/watch_trained_agent.py --track 0 --load_path Training/track2_policy_gradients/odevzdany_agent --render --fps 40
```
# Car Racing
## Exploration
```bash
python3 exploration/watch_car_heuristic.py
python3 -m gymnasium.envs.box2d.car_racing
```
## Train and evaluate
### Track 3
```bash
python3 Training/track3_cars/train_cars.py
python3 Training/track3_cars/train_cars_cropped.py
python3 eval.py --track 2 --load_path Training/track3_cars/odevzdany_agent 
```
### Track 4
#### Collect data
```bash
python3 Training/track4_cars_pretraining/collect_observation.py 
python3 Training/track4_cars_pretraining/collect_human_observation.py 
python3 Training/track4_cars_pretraining/collect_observation_from_agent.py --weights Training/track3_cars/odevzdany_agent/weights.pth
python3 Training/track4_cars_pretraining/display_some_observations.py 
python3 Training/track4_cars_pretraining/animated_observations.py --npz_path data/car_agent_data.npz
```
```bash
python3 Training/track4_cars_pretraining/train_cars_pretraining.py
python3 Training/track4_cars_pretraining/train_cars_bc.py
python3 eval.py --track 3 --load_path Training/track4_cars_pretraining/agent 

```
## Visualizations
```bash
python3 visualization/car_saliency.py   --load_path Training/track3_cars/odevzdany_agent   --frames 500   --device cpu
python3 visualization/car_saliency.py   --load_path Training/track3_cars/agent_druhy_pokus   --frames 500   --device cpu
python3 visualization/car_saliency.py   --load_path Training/track3_cars/agent_treti_pokus   --frames 500   --device cpu --thr 0.1
python3 visualization/car_saliency.py   --load_path Training/track3_cars/agent_cropped   --frames 500   --device cpu --thr 0.3
python3 visualization/watch_trained_agent.py --track 3 --load_path Training/track4_cars_pretraining/agent --render --fps 40
python3 visualization/watch_trained_agent.py --track 3 --load_path Training/track3_cars/odevzdany_agent --render --fps 40
```