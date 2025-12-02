# How to run the code
Run from project root directory. You can use these to copy paste in your terminal.
Venv (Sarka):
sarka@SARKA-Thinkpad:/mnt/c/Users/sarka/PycharmProjects/Reinforcement-learning$ 
```bash
source ~/.virtualenvs/Reinforcement-learning/bin/activate
```
## Exploration
### Cars:
```bash
python3 -m gymnasium.envs.box2d.car_racing
```
```bash
python3 exploration/watch_car.py
```
### Lunar lander:
```bash
python3 exploration/watch_landing.py
```

## Track 1
````bash
python3 Training/track1_dqn/train_dqn.py
````
Evaluate like our teachers:
````bash
python3 eval.py --track 0 --load_path Training/track1_dqn/agent
````
Watch trained agent:
```bash
python3 watch_trained_agent.py --track 0 --load_path Training/track1_dqn/odevzdany_agent1 --render --fps 40
```
Visualize value heatmaps:
```bash
python3 visualize_heatmap.py --track 0 --load_path Training/track1_dqn/odevzdany_agent1
```
## Track 2 
````bash
python3 Training/track2_policy_gradients/train_pg.py 
````
````bash
python3 eval.py --track 1 --load_path Training/track2_policy_gradients/agent 
````
````bash
python3 watch_trained_agent.py --track 1 --load_path Training/track2_policy_gradients/agent --render --fps 40
````
````bash
python3 visualize_heatmap.py --track 1 --load_path Training/track2_policy_gradients/agent
````
````bash
python3 visualize_run.py --track 1 --load_path Training/track2_policy_gradients/agent --eps 10
````
## Track 3
````bash
python3 Training/track3_cars/display_some_observations.py 
````
````bash
python3 Training/track3_cars/train_cars.py
````
````bash
python3 watch_trained_agent.py --track 2 --load_path Training/track3_cars/agent --render --fps 40
````
````bash
python3 eval.py --track 2 --load_path Training/track3_cars/agent 
````

## Track 4
This saves observations from random policy to `Training/track4_cars_pretraining/data/car_random_data.npz` (numpy zip file).
````bash
 python3 Training/track4_cars_pretraining/collect_observation.py 
````
This saves observations from us playing (WASD or arrows) to `Training/track4_cars_pretraining/data/car_human_data.npz` (numpy zip file).
````bash
 python3 Training/track4_cars_pretraining/collect_human_observation.py 
````
This loads the saved observations and displays 4 of them.
````bash
python3 Training/track4_cars_pretraining/display_some_observations.py 
````
````bash
python3 Training/track4_cars_pretraining/train_cars_pretraining.py
````
````bash
python3 watch_trained_agent.py --track 3 --load_path Training/track4_cars_pretraining/agent --render --fps 40
````
````bash
python3 eval.py --track 3 --load_path Training/track4_cars_pretraining/agent 
````

# Watch trained cars agent
````bash
python3 visualize_saliency.py   --weights Training/track3_cars/agent_druhy_pokus/weights.pth   --frames 500   --device cpu
````