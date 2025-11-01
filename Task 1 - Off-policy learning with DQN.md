
## Agent description

#### DQN agent
DQN refers to a Deep Q-Network, a neural network combined with Q-learning, meaning instead of classic gradient descent it implements a q-learning algorithm.

Let us have a tuple of four elements
- state, action in time *t*, reward for the action performed
- the next state (state in time *t + 1*)

We call this tuple an **experience**. In a DQN, all experiences encountered in a particular trajectory are stored in a structure called the **replay buffer**. After a certain number of steps in the environment, a minibatch is chosen from the replay buffer (size of minibatch is given as a parameter at the beginning of the training and is constant) and a minibatch update is performed. Similarly to minibatch update in GD, the gradients are averaged (summed and the divided by the size of the minibatch).

(Note: Replay buffer is of fixed (but large) size and if filled, the oldest entries should be replaced by new ones.)

#### Agent utilizing double-Q learning with target network
Target networks serve to fix the "target" of the q-learning for a fixed number of iterations (as a moving target after each update proves to be problematic to handle). Instead of storing and updating weights for only one network (the *main* network, $\theta$ ), we create a copy called the *target* network ($\theta_t$). In the (single) q-learning approach, this target network is used as the *target* of the computation of the maximizing state-action pair for several iterations (for the purpose of updating the weights of the main network $\theta$), after which it is synced with the main network ($\theta_t \leftarrow \theta$ ).

In double q-learning approach (a Double DQN) we perform the double-q learning update with the main and target networks serving as the two estimators of the q-values (first the arg max is computed using the main network and then fed into the target network).

#### Epsilon-greedy exploration
In Q-learning, instead of always choosing the maximizing action, with probability $\epsilon$ we choose a random action instead (exploration). Epsilon should decrease (eg. linear decay) towards 0. 

#### Polyak averaging (for "soft" target network updates)
Instead of synchronizing the target and main network every N steps, the target network is updated at every turn, as a linear combination of the target and main networks. Given $\rho \in (0, 1)$ (typically close to zero), the update is $$ \theta_t \leftarrow \rho . \theta + (1-\rho).\theta_t$$
